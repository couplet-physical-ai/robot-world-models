"""MPPI receding-horizon planner over the learned ensemble world model.

Each of K sampled action sequences (temporally correlated Gaussian noise around
the warm-started mean) is rolled out through every ensemble member in one
batched pass ([E, K, 18] states). A sequence's cost is the mean over members of
the summed stage costs plus an uncertainty penalty on the members'
disagreement in predicted position. The rack is known geometry (a map), so the
clearance barrier is computed analytically on predicted positions.

Optional disturbance observer (``dob``): the planner compares each new
observation with the model's one-step prediction from the previous
observation/action, low-pass filters the velocity residual and adds it to every
predicted step. This is the standard offset-free MPC fix for unmodelled
constant-ish forces (payload, steady wind).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from robot_world_models.quadrotor.env import GRAVITY, QuadParams, RackGeometry
from robot_world_models.quadrotor.world_model import WorldModel


@dataclass(frozen=True)
class MPPIConfig:
    samples: int = 256
    horizon: int = 25
    iterations: int = 1
    temperature: float = 0.1  # relative to (mean - min) cost of the batch
    noise_std: tuple[float, float, float, float] = (0.08, 0.25, 0.25, 0.15)
    noise_beta: float = 0.7  # AR(1) temporal correlation of the sampled noise
    members: int = 5  # use the first `members` ensemble members (1 = single model)
    unc_weight: float = 2.0
    dob: bool = False
    dob_alpha: float = 0.1
    dob_max: float = 0.12  # m/s per step clamp (6 m/s^2)
    # stage-cost weights
    w_pos: float = 2.0
    w_vel: float = 0.1
    v_max: float = 1.5
    w_speed: float = 10.0
    w_clear: float = 200.0
    clear_margin: float = 0.3
    w_crash: float = 1000.0
    w_floor: float = 100.0
    w_tilt: float = 20.0
    max_tilt_deg: float = 40.0
    w_yaw: float = 0.5
    w_effort: float = 0.05
    w_smooth: float = 0.5
    w_terminal: float = 10.0


class MPPIPlanner:
    def __init__(
        self,
        model: WorldModel,
        cfg: MPPIConfig | None = None,
        params: QuadParams | None = None,
        rack: RackGeometry | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.cfg = cfg or MPPIConfig()
        self.params = params or QuadParams()
        self.rack = rack or RackGeometry()
        self.goal = torch.as_tensor(self.rack.goal, dtype=torch.float32)
        self.goal_dir = torch.tensor(
            [math.cos(self.rack.goal_yaw), math.sin(self.rack.goal_yaw)], dtype=torch.float32
        )
        self.rack_c = torch.as_tensor(self.rack.center, dtype=torch.float32)
        self.rack_h = torch.as_tensor(self.rack.half_size, dtype=torch.float32)
        hover_thrust = self.params.mass * GRAVITY
        self.hover = torch.tensor(
            [2.0 * hover_thrust / (4 * self.params.max_rotor_thrust) - 1.0, 0.0, 0.0, 0.0]
        )
        self.noise_std = torch.as_tensor(self.cfg.noise_std, dtype=torch.float32)
        self.members = slice(0, self.cfg.members)
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.gen = torch.Generator().manual_seed(seed)
        self.mean = self.hover.repeat(self.cfg.horizon, 1)
        self.prev_obs: torch.Tensor | None = None
        self.prev_action: torch.Tensor | None = None
        self.disturbance = torch.zeros(3)
        self.last_wall_s = 0.0

    # ------------------------------------------------------------------ costs
    def _clearance(self, pos: torch.Tensor) -> torch.Tensor:
        q = (pos - self.rack_c).abs() - self.rack_h
        outside = q.clamp_min(0.0).norm(dim=-1)
        inside = q.max(dim=-1).values.clamp_max(0.0)
        return outside + inside - self.params.bounding_radius

    def _stage_cost(self, s: torch.Tensor, a: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        d = s[..., 0:3] - self.goal
        dist = d.norm(dim=-1)
        speed2 = (s[..., 3:6] ** 2).sum(-1)
        # Huber-style distance: linear far away (bounded pull), quadratic near.
        cost = c.w_pos * torch.where(dist < 0.5, dist**2, dist - 0.25)
        cost = cost + c.w_vel * speed2
        cost = cost + c.w_speed * (speed2.sqrt() - c.v_max).clamp_min(0.0) ** 2
        clr = self._clearance(s[..., 0:3])
        cost = cost + c.w_clear * (c.clear_margin - clr).clamp_min(0.0) ** 2
        cost = cost + c.w_crash * (clr < 0.0).float()
        cost = cost + c.w_floor * (0.4 - s[..., 2]).clamp_min(0.0) ** 2
        cos_tilt = s[..., 14]
        cost = cost + c.w_tilt * (math.cos(math.radians(c.max_tilt_deg)) - cos_tilt).clamp_min(0.0)
        heading = s[..., [6, 9]]  # body x axis projected on the world xy plane
        hn = heading.norm(dim=-1).clamp_min(1e-6)
        cost = cost + c.w_yaw * (1.0 - (heading * self.goal_dir).sum(-1) / hn)
        cost = cost + c.w_effort * ((a - self.hover) ** 2).sum(-1)
        cost = cost + c.w_smooth * ((a - a_prev) ** 2).sum(-1)
        return cost

    # --------------------------------------------------------------- planning
    def _update_disturbance(self, obs: torch.Tensor) -> None:
        if self.prev_obs is None or self.prev_action is None:
            return
        with torch.no_grad():
            e = self.cfg.members
            s = self.prev_obs.expand(e, 1, -1)
            a = self.prev_action.expand(e, 1, -1)
            pred = self.model.step(s, a, self.members).mean(0)[0]
        prev_v = self.prev_obs[3:6]
        resid = (obs[3:6] - prev_v) - (pred[3:6] - prev_v) - self.disturbance
        alpha = self.cfg.dob_alpha
        # residual relative to the corrected prediction -> integrate (I-action)
        self.disturbance = (self.disturbance + alpha * resid).clamp(
            -self.cfg.dob_max, self.cfg.dob_max
        )

    def _sample_noise(self) -> torch.Tensor:
        c = self.cfg
        eps = torch.randn(c.samples, c.horizon, 4, generator=self.gen)
        beta = c.noise_beta
        scale = math.sqrt(1.0 - beta * beta)
        out = torch.empty_like(eps)
        out[:, 0] = eps[:, 0]
        for t in range(1, c.horizon):
            out[:, t] = beta * out[:, t - 1] + scale * eps[:, t]
        out = out * self.noise_std
        out[0] = 0.0  # always evaluate the warm-started mean itself
        return out

    def rollout_costs(
        self, s0: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """s0 [18], actions [K, H, 4] -> (total cost [K], positions [E, K, H, 3])."""
        c = self.cfg
        e = c.members
        k = actions.shape[0]
        s = s0.expand(e, k, -1).contiguous()
        total = torch.zeros(e, k)
        unc = torch.zeros(k)
        a_prev = (self.prev_action if self.prev_action is not None else self.hover).expand(k, -1)
        positions = []
        dist_v = self.disturbance if c.dob else None
        for t in range(c.horizon):
            a = actions[:, t]
            ae = a.expand(e, -1, -1)
            s = self.model.step(s, ae, self.members)
            if dist_v is not None:
                s = torch.cat(
                    [
                        s[..., 0:3] + 0.5 * self.params.control_dt * dist_v,
                        s[..., 3:6] + dist_v,
                        s[..., 6:],
                    ],
                    dim=-1,
                )
            total = total + self._stage_cost(s, a, a_prev)
            if e > 1:
                unc = unc + s[..., 0:3].var(dim=0).sum(-1).sqrt()
            positions.append(s[..., 0:3])
            a_prev = a
        d = s[..., 0:3] - self.goal
        total = total + c.w_terminal * (d.norm(dim=-1) + 0.5 * s[..., 3:6].norm(dim=-1))
        cost = total.mean(0) + c.unc_weight * unc
        return cost, torch.stack(positions, dim=2)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        c = self.cfg
        s0 = torch.as_tensor(obs, dtype=torch.float32)
        if c.dob:
            self._update_disturbance(s0)
        for _ in range(c.iterations):
            noise = self._sample_noise()
            actions = (self.mean.unsqueeze(0) + noise).clamp(-1.0, 1.0)
            cost, _ = self.rollout_costs(s0, actions)
            spread = (cost.mean() - cost.min()).clamp_min(1e-6)
            w = torch.softmax(-(cost - cost.min()) / (c.temperature * spread), dim=0)
            self.mean = (w[:, None, None] * actions).sum(0)
        action = self.mean[0].clone()
        # Warm start: shift by one step, repeat the last action.
        self.mean = torch.cat([self.mean[1:], self.mean[-1:]], dim=0)
        self.prev_obs = s0
        self.prev_action = action
        self.last_wall_s = time.perf_counter() - t0
        return action.numpy().astype(np.float64)


def with_overrides(cfg: MPPIConfig, **kw: object) -> MPPIConfig:
    return replace(cfg, **kw)  # type: ignore[arg-type]
