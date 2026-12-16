# pyright: reportAttributeAccessIssue=false
# (mujoco's bindings are a compiled module without type stubs.)
"""MuJoCo quadrotor in front of a synthetic box-obstacle scene (simulation only).

The vehicle is a ~1 kg X-configuration quadrotor written from scratch for this
experiment. Every physical number in :class:`QuadParams` is an *assumption* for
a small illustrative quadrotor, not a measured vehicle value.

Interface (shared by every controller in this package):

* action vector ``a`` in ``[-1, 1]^4``: thrust and body-rate values consumed
  only by the in-process MuJoCo model; no external control transport exists.
* a fixed inner body-rate P loop (with gyroscopic feed-forward) runs at the
  physics rate (200 Hz), mixes to four rotor thrusts and clips them to
  ``[0, max_rotor_thrust]``. Rotors are ideal: no motor lag.
* state ``s`` (18,): position (3, world), velocity (3, world), rotation matrix
  world-from-body flattened row-major (9), body angular velocity (3).

Disturbances are applied through ``xfrc_applied`` on the vehicle body: linear
aerodynamic drag ``-drag_coeff * v`` (always) plus scenario wind gusts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

STATE_DIM = 18
ACTION_DIM = 4
GRAVITY = 9.81

CONDITIONS: tuple[str, ...] = (
    "nominal",
    "wind_gusts",
    "heavy_payload",
    "sensor_noise",
    "start_near_rack",
)


@dataclass(frozen=True)
class QuadParams:
    """Physical and interface parameters. All values are assumptions."""

    mass: float = 1.0  # kg, total take-off mass (frame, battery, camera)
    inertia: tuple[float, float, float] = (0.0075, 0.0075, 0.013)  # kg m^2
    arm_length: float = 0.17  # m, centre to rotor axis (X layout, 45 deg arms)
    prop_radius: float = 0.0635  # m (5-inch propellers)
    max_rotor_thrust: float = 5.0  # N per rotor -> thrust/weight ~2.0
    yaw_moment_coeff: float = 0.016  # m, rotor drag torque per newton of thrust
    drag_coeff: float = 0.25  # N/(m/s), isotropic linear translational drag
    bounding_radius: float = 0.25  # m, sphere used for the clearance metric
    max_rates: tuple[float, float, float] = (3.0, 3.0, 1.5)  # rad/s at |a|=1
    rate_gain: tuple[float, float, float] = (25.0, 25.0, 12.0)  # 1/s inner rate P
    physics_dt: float = 0.005  # s (200 Hz physics + inner rate loop)
    control_dt: float = 0.02  # s (50 Hz outer loop / planner / PID)


@dataclass(frozen=True)
class RackGeometry:
    """A solid box obstacle with an illustrative target point on its -y face."""

    center: tuple[float, float, float] = (0.0, 0.3, 1.5)
    half_size: tuple[float, float, float] = (2.0, 0.3, 1.5)
    tag_pos: tuple[float, float, float] = (0.0, 0.0, 1.5)
    standoff: float = 1.0  # m in front of the tag (-y)

    @property
    def goal(self) -> np.ndarray:
        t = np.asarray(self.tag_pos, dtype=np.float64)
        return t + np.array([0.0, -self.standoff, 0.0])

    @property
    def goal_yaw(self) -> float:
        return math.pi / 2  # body +x (camera) faces the tag (+y)


@dataclass
class Gust:
    t0: float
    duration: float
    peak: np.ndarray  # (3,) N

    def force(self, t: float) -> np.ndarray:
        if t < self.t0 or t > self.t0 + self.duration:
            return np.zeros(3)
        phase = (t - self.t0) / self.duration
        return self.peak * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))


@dataclass
class Scenario:
    condition: str
    seed: int
    start_pos: np.ndarray
    start_vel: np.ndarray
    start_yaw: float
    payload_scale: float = 1.0
    steady_wind: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gusts: list[Gust] = field(default_factory=list)
    # state-estimate noise std: position m, velocity m/s, attitude rad, rate rad/s
    obs_noise: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    time_limit: float = 8.0

    def wind_force(self, t: float) -> np.ndarray:
        f = self.steady_wind.copy()
        for g in self.gusts:
            f += g.force(t)
        return f


def make_scenario(condition: str, seed: int, time_limit: float = 8.0) -> Scenario:
    """Seeded scenario for one evaluation condition."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
    rng = np.random.default_rng([seed, CONDITIONS.index(condition)])
    goal_yaw = RackGeometry().goal_yaw
    if condition == "start_near_rack":
        # The obstacle face is at y = 0; centre 0.38-0.45 m from it (0.13-0.20 m bounding
        # clearance) and drifting towards it at up to 0.3 m/s.
        pos = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-0.45, -0.38), rng.uniform(1.0, 2.0)])
        vel = np.array([0.0, rng.uniform(0.0, 0.3), 0.0])
        yaw = goal_yaw + rng.uniform(-0.3, 0.3)
    else:
        pos = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-3.2, -2.4), rng.uniform(0.8, 2.2)])
        vel = np.zeros(3)
        yaw = goal_yaw + rng.uniform(-0.5, 0.5)
    sc = Scenario(condition, seed, pos, vel, float(yaw), time_limit=time_limit)
    if condition == "wind_gusts":
        az = rng.uniform(0, 2 * math.pi)
        sc.steady_wind = rng.uniform(0.2, 0.6) * np.array([math.cos(az), math.sin(az), 0.0])
        starts = np.sort(rng.uniform(0.5, time_limit - 1.5, size=3))
        for t0 in starts:
            az = rng.uniform(0, 2 * math.pi)
            mag = rng.uniform(1.0, 2.5)  # N, i.e. 10-25 % of the vehicle weight
            peak = mag * np.array([math.cos(az), math.sin(az), rng.uniform(-0.3, 0.3)])
            sc.gusts.append(Gust(float(t0), float(rng.uniform(0.5, 1.5)), peak))
    elif condition == "heavy_payload":
        sc.payload_scale = 1.2
    elif condition == "sensor_noise":
        sc.obs_noise = (0.04, 0.06, 0.02, 0.05)
    return sc


def quad_mjcf(params: QuadParams, rack: RackGeometry | None) -> str:
    """MJCF string for the vehicle, a floor and (optionally) the rack."""
    d = params.arm_length / math.sqrt(2.0)
    km = params.yaw_moment_coeff
    ix, iy, iz = params.inertia
    # Rotor order: front-right, rear-left, front-left, rear-right (quad-X).
    # spin: +1 = clockwise from above -> reaction torque +z on the body.
    rotors = [(d, -d, -1), (-d, d, -1), (d, d, 1), (-d, -d, 1)]
    rotor_xml = []
    actuator_xml = []
    for i, (x, y, s) in enumerate(rotors):
        rotor_xml.append(
            f'<geom name="arm{i}" type="capsule" fromto="0 0 0 {x:.4f} {y:.4f} 0" size="0.008"'
            f' rgba="0.2 0.2 0.2 1"/>'
            f'<geom name="prop{i}" type="cylinder" pos="{x:.4f} {y:.4f} 0.02"'
            f' size="{params.prop_radius} 0.004" rgba="0.6 0.6 0.9 0.5"/>'
            f'<site name="rotor{i}" pos="{x:.4f} {y:.4f} 0.02"/>'
        )
        actuator_xml.append(
            f'<motor name="m{i}" site="rotor{i}" gear="0 0 1 0 0 {s * km:.5f}"'
            f' ctrllimited="true" ctrlrange="0 {params.max_rotor_thrust}"/>'
        )
    rack_xml = ""
    if rack is not None:
        c, h, t = rack.center, rack.half_size, rack.tag_pos
        rack_xml = (
            f'<geom name="rack" type="box" pos="{c[0]} {c[1]} {c[2]}"'
            f' size="{h[0]} {h[1]} {h[2]}" rgba="0.7 0.5 0.2 1"/>'
            f'<geom name="tag" type="box" pos="{t[0]} {t[1] - 0.002} {t[2]}"'
            f' size="0.08 0.001 0.08" rgba="0 0 0 1" contype="0" conaffinity="0"/>'
        )
    return f"""
<mujoco model="quadrotor_rack">
  <option timestep="{params.physics_dt}" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" rgba="0.8 0.8 0.8 1"/>
    {rack_xml}
    <body name="quad" pos="0 0 1">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="{params.mass}" diaginertia="{ix} {iy} {iz}"/>
      <geom name="hull" type="box" size="0.05 0.05 0.02" rgba="0.1 0.1 0.1 1"/>
      {"".join(rotor_xml)}
    </body>
  </worldbody>
  <actuator>{"".join(actuator_xml)}</actuator>
</mujoco>
"""


def box_signed_distance(points: np.ndarray, rack: RackGeometry) -> np.ndarray:
    """Signed distance from points (..., 3) to the rack box (negative inside)."""
    q = np.abs(points - np.asarray(rack.center)) - np.asarray(rack.half_size)
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(axis=-1), 0.0)
    return outside + inside


def yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _small_rotation(rv: np.ndarray) -> np.ndarray:
    """Rotation matrix for rotation vector rv (Rodrigues)."""
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * kx @ kx


class QuadrotorEnv:
    """Quadrotor + rack world with seeded disturbances. One instance per worker."""

    def __init__(
        self,
        params: QuadParams | None = None,
        rack: RackGeometry | None = None,
        with_rack: bool = True,
    ) -> None:
        self.params = params or QuadParams()
        self.rack = rack or RackGeometry()
        self.with_rack = with_rack
        self.model = mujoco.MjModel.from_xml_string(
            quad_mjcf(self.params, self.rack if with_rack else None)
        )
        self.data = mujoco.MjData(self.model)
        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "quad")
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._nominal_mass = float(self.model.body_mass[self.body_id])
        self._nominal_inertia = self.model.body_inertia[self.body_id].copy()
        self.substeps = round(self.params.control_dt / self.params.physics_dt)
        p = self.params
        d = p.arm_length / math.sqrt(2.0)
        km = p.yaw_moment_coeff
        rotors = [(d, -d, -1), (-d, d, -1), (d, d, 1), (-d, -d, 1)]
        # wrench [T, tau_x, tau_y, tau_z] = A @ f
        a_mat = np.array(
            [
                [1.0] * 4,
                [y for _, y, _ in rotors],
                [-x for x, _, _ in rotors],
                [s * km for *_, s in rotors],
            ]
        )
        self.mixer = np.linalg.inv(a_mat)
        self.max_total_thrust = 4 * p.max_rotor_thrust
        self.inertia_nominal = np.asarray(p.inertia)
        self.scenario: Scenario | None = None
        self.rng = np.random.default_rng(0)
        self.t = 0.0
        self.crashed = False
        self.crash_reason = ""
        self.last_wind = np.zeros(3)
        self.last_rotor = np.zeros(4)

    # ------------------------------------------------------------------ helpers
    @property
    def hover_action(self) -> np.ndarray:
        """Normalised action that hovers the *nominal* vehicle."""
        thrust = self.params.mass * GRAVITY
        return np.array([2.0 * thrust / self.max_total_thrust - 1.0, 0.0, 0.0, 0.0])

    def true_state(self) -> np.ndarray:
        s = np.empty(STATE_DIM)
        s[0:3] = self.data.qpos[0:3]
        s[3:6] = self.data.qvel[0:3]
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        s[6:15] = mat
        s[15:18] = self.data.qvel[3:6]
        return s

    def clearance(self, pos: np.ndarray | None = None) -> float:
        """Rack clearance of the bounding sphere (m); +inf without a rack."""
        if not self.with_rack:
            return math.inf
        p = self.data.qpos[0:3] if pos is None else pos
        return float(box_signed_distance(np.asarray(p), self.rack)) - self.params.bounding_radius

    def observe(self) -> np.ndarray:
        s = self.true_state()
        assert self.scenario is not None
        sp, sv, sa, sw = self.scenario.obs_noise
        if sp == 0 and sv == 0 and sa == 0 and sw == 0:
            return s
        s[0:3] += self.rng.normal(0, sp, 3)
        s[3:6] += self.rng.normal(0, sv, 3)
        rot = s[6:15].reshape(3, 3) @ _small_rotation(self.rng.normal(0, sa, 3))
        s[6:15] = rot.reshape(9)
        s[15:18] += self.rng.normal(0, sw, 3)
        return s

    # ---------------------------------------------------------------- lifecycle
    def reset(self, scenario: Scenario) -> np.ndarray:
        self.scenario = scenario
        self.rng = np.random.default_rng([scenario.seed, 7919])
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.body_id] = self._nominal_mass * scenario.payload_scale
        self.model.body_inertia[self.body_id] = self._nominal_inertia * scenario.payload_scale
        self.data.qpos[0:3] = scenario.start_pos
        self.data.qpos[3:7] = yaw_to_quat(scenario.start_yaw)
        self.data.qvel[0:3] = scenario.start_vel
        self.data.ctrl[:] = self.params.mass * GRAVITY / 4
        mujoco.mj_forward(self.model, self.data)
        self.t = 0.0
        self.crashed = False
        self.crash_reason = ""
        self.last_wind = np.zeros(3)
        self.last_rotor = self.data.ctrl.copy()
        return self.observe()

    def _rate_loop(self, thrust: float, rate_sp: np.ndarray) -> np.ndarray:
        omega = self.data.qvel[3:6]
        j = self.inertia_nominal
        torque = j * np.asarray(self.params.rate_gain) * (rate_sp - omega)
        torque += np.cross(omega, j * omega)
        f = self.mixer @ np.array([thrust, *torque])
        return np.clip(f, 0.0, self.params.max_rotor_thrust)

    def _check_crash(self) -> None:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if self.body_id in (b1, b2):
                self.crashed = True
                other = c.geom2 if b1 == self.body_id else c.geom1
                self.crash_reason = "floor" if other == self.floor_id else "rack"
                return
        if self.data.xmat[self.body_id][8] < 0.0:  # body z axis points down
            self.crashed = True
            self.crash_reason = "flip"

    def step(self, action: np.ndarray) -> np.ndarray:
        """Advance one control period (50 Hz). Returns the (noisy) observation."""
        assert self.scenario is not None
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        thrust = (a[0] + 1.0) * 0.5 * self.max_total_thrust
        rate_sp = a[1:4] * np.asarray(self.params.max_rates)
        rotor_sum = np.zeros(4)
        for _ in range(self.substeps):
            f = self._rate_loop(thrust, rate_sp)
            self.data.ctrl[:] = f
            rotor_sum += f
            wind = self.scenario.wind_force(self.t)
            drag = -self.params.drag_coeff * self.data.qvel[0:3]
            self.data.xfrc_applied[self.body_id, 0:3] = drag + wind
            mujoco.mj_step(self.model, self.data)
            self.t += self.params.physics_dt
            self.last_wind = wind
            if not self.crashed:
                self._check_crash()
        self.last_rotor = rotor_sum / self.substeps
        return self.observe()

    @property
    def time_up(self) -> bool:
        assert self.scenario is not None
        return self.t >= self.scenario.time_limit - 1e-9
