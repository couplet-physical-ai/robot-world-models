"""Cascaded position/velocity/attitude controller used as a simulated baseline.

position P -> velocity PI (with anti-windup) -> thrust vector -> attitude P
-> body-rate setpoints. The body-rate loop itself lives in the environment
(shared with the learned planner), so both methods use the same action
interface. The controller only knows the *nominal* mass; the velocity
integrator absorbs payload and steady wind, as in a common controller pattern.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot_world_models.quadrotor.env import GRAVITY, QuadParams


@dataclass(frozen=True)
class PIDGains:
    # Values chosen by hand on nominal scenarios with seeds outside the
    # evaluation set (see docs/experiments/quadrotor-world-model.md).
    pos_p_xy: float = 1.0  # (m/s)/m
    pos_p_z: float = 1.2
    vel_p_xy: float = 2.4  # (m/s^2)/(m/s)
    vel_p_z: float = 4.0
    vel_i_xy: float = 0.8  # (m/s^2)/m
    vel_i_z: float = 2.0
    vel_d: float = 0.0
    max_vel_xy: float = 1.5  # m/s
    max_vel_z: float = 1.0
    max_tilt: float = math.radians(35.0)
    max_int_acc: float = 4.0  # m/s^2 anti-windup clamp on the integrator
    att_p_rp: float = 7.0  # (rad/s)/rad
    att_p_yaw: float = 3.0


class CascadedPID:
    def __init__(
        self,
        goal: np.ndarray,
        goal_yaw: float,
        params: QuadParams | None = None,
        gains: PIDGains | None = None,
    ) -> None:
        self.params = params or QuadParams()
        self.gains = gains or PIDGains()
        self.goal = np.asarray(goal, dtype=np.float64)
        self.goal_yaw = goal_yaw
        self.dt = self.params.control_dt
        self.integral = np.zeros(3)

    def reset(self) -> None:
        self.integral = np.zeros(3)

    def act(self, obs: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
        g = self.gains
        p = self.params
        goal_pos = self.goal if goal is None else goal
        pos, vel = obs[0:3], obs[3:6]
        rot = obs[6:15].reshape(3, 3)

        # Position P -> velocity setpoint (saturated).
        v_sp = np.array([g.pos_p_xy, g.pos_p_xy, g.pos_p_z]) * (goal_pos - pos)
        vxy = float(np.linalg.norm(v_sp[:2]))
        if vxy > g.max_vel_xy:
            v_sp[:2] *= g.max_vel_xy / vxy
        v_sp[2] = np.clip(v_sp[2], -g.max_vel_z, g.max_vel_z)

        # Velocity PI -> acceleration setpoint.
        v_err = v_sp - vel
        kp = np.array([g.vel_p_xy, g.vel_p_xy, g.vel_p_z])
        ki = np.array([g.vel_i_xy, g.vel_i_xy, g.vel_i_z])
        acc_sp = kp * v_err + self.integral
        # Tilt limit on the horizontal acceleration.
        max_h = (GRAVITY + acc_sp[2]) * math.tan(g.max_tilt)
        ah = float(np.linalg.norm(acc_sp[:2]))
        saturated = ah > max(max_h, 0.1)
        if saturated:
            acc_sp[:2] *= max(max_h, 0.1) / ah
        # Conditional integration (anti-windup).
        if not saturated:
            self.integral = np.clip(
                self.integral + ki * v_err * self.dt, -g.max_int_acc, g.max_int_acc
            )

        # Thrust vector and desired attitude.
        f_des = p.mass * (acc_sp + np.array([0.0, 0.0, GRAVITY]))
        z_b = rot[:, 2]
        thrust = float(np.dot(f_des, z_b))
        z_d = f_des / max(float(np.linalg.norm(f_des)), 1e-6)
        x_c = np.array([math.cos(self.goal_yaw), math.sin(self.goal_yaw), 0.0])
        y_d = np.cross(z_d, x_c)
        y_d /= max(float(np.linalg.norm(y_d)), 1e-6)
        x_d = np.cross(y_d, z_d)
        r_d = np.stack([x_d, y_d, z_d], axis=1)

        # Geometric attitude error (Lee et al. 2010) -> body-rate setpoint.
        e_mat = 0.5 * (r_d.T @ rot - rot.T @ r_d)
        e_r = np.array([e_mat[2, 1], e_mat[0, 2], e_mat[1, 0]])
        rate_sp = -np.array([g.att_p_rp, g.att_p_rp, g.att_p_yaw]) * e_r

        a = np.empty(4)
        a[0] = 2.0 * thrust / (4 * p.max_rotor_thrust) - 1.0
        a[1:4] = rate_sp / np.asarray(p.max_rates)
        return np.clip(a, -1.0, 1.0)
