"""Seeded scenario suite: run every method on every condition and summarise.

Success = the *true* vehicle state stays within ``SUCCESS_RADIUS`` of the
standoff point with speed below ``SUCCESS_SPEED`` for ``HOLD_SECONDS``
consecutive seconds, and the episode never crashes (rack/floor contact or a
flip). Controllers only see the (possibly noisy) observation.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np

from robot_world_models.quadrotor.env import CONDITIONS, QuadrotorEnv, make_scenario
from robot_world_models.quadrotor.pid import CascadedPID
from robot_world_models.quadrotor.planner import MPPIConfig, MPPIPlanner

SUCCESS_RADIUS = 0.15  # m
SUCCESS_SPEED = 0.2  # m/s
HOLD_SECONDS = 1.0
RMS_WINDOW_S = 3.0  # RMS hold error over the final 3 s of each episode

METHODS: tuple[str, ...] = ("pid", "mppi_ens", "mppi_ens_dob", "mppi_single_dob")
METHOD_LABELS = {
    "pid": "Cascaded PID (baseline)",
    "mppi_ens": "WM-MPPI, 5-model ensemble",
    "mppi_ens_dob": "WM-MPPI, ensemble + disturbance observer",
    "mppi_single_dob": "WM-MPPI, single model + disturbance observer",
}


def planner_config(method: str, base: MPPIConfig | None = None) -> MPPIConfig:
    cfg = base or MPPIConfig()
    if method == "mppi_ens":
        return replace(cfg, members=5, dob=False)
    if method == "mppi_ens_dob":
        return replace(cfg, members=5, dob=True)
    if method == "mppi_single_dob":
        return replace(cfg, members=1, dob=True, unc_weight=0.0)
    raise ValueError(f"not a planner method: {method}")


def eval_seeds(seed: int, episodes: int) -> list[int]:
    """Evaluation seeds (disjoint from data-collection seeds >= 100000 and the
    900-series used while tuning)."""
    return [1000 * (seed + 1) + i for i in range(episodes)]


@dataclass
class EpisodeResult:
    method: str
    condition: str
    seed: int
    success: bool
    crashed: bool
    crash_reason: str
    settle_time_s: float  # start of the first qualifying 1 s hold (nan if none)
    min_clearance_m: float
    rms_hold_error_m: float  # final 3 s (nan if crashed)
    final_error_m: float
    effort: float  # mean over steps of sum_i (f_i / f_max)^2
    action_jerk: float  # mean |a_t - a_{t-1}| (normalised units)
    planner_ms_mean: float
    planner_ms_p95: float
    steps: int


def hold_window(err: np.ndarray, speed: np.ndarray, steps_needed: int) -> int:
    """Index of the first step starting a run of ``steps_needed`` qualifying
    steps, or -1."""
    ok = (err < SUCCESS_RADIUS) & (speed < SUCCESS_SPEED)
    run = 0
    for i, flag in enumerate(ok):
        run = run + 1 if flag else 0
        if run >= steps_needed:
            return i - steps_needed + 1
    return -1


def run_episode(
    env: QuadrotorEnv,
    act: Callable[[np.ndarray], np.ndarray],
    method: str,
    condition: str,
    seed: int,
    time_limit: float = 8.0,
    wall_time: Callable[[], float] | None = None,
) -> tuple[EpisodeResult, dict[str, np.ndarray]]:
    sc = make_scenario(condition, seed, time_limit=time_limit)
    obs = env.reset(sc)
    goal = env.rack.goal
    dt = env.params.control_dt
    pos, vel, est, wind, acts, rotor, walls = [], [], [], [], [], [], []
    min_clr = env.clearance()
    while not env.time_up and not env.crashed:
        a = act(obs)
        if wall_time is not None:
            walls.append(wall_time())
        est.append(obs[0:3].copy())
        obs = env.step(a)
        s = env.true_state()
        pos.append(s[0:3])
        vel.append(s[3:6])
        wind.append(env.last_wind.copy())
        acts.append(a)
        rotor.append(env.last_rotor.copy())
        min_clr = min(min_clr, env.clearance())
    p = np.asarray(pos)
    v = np.asarray(vel)
    err = np.linalg.norm(p - goal, axis=1)
    speed = np.linalg.norm(v, axis=1)
    hold_steps = round(HOLD_SECONDS / dt)
    start = hold_window(err, speed, hold_steps)
    crashed = env.crashed
    w = round(RMS_WINDOW_S / dt)
    a_arr = np.asarray(acts)
    f = np.asarray(rotor) / env.params.max_rotor_thrust
    wall_ms = np.asarray(walls) * 1000.0 if walls else np.zeros(1)
    res = EpisodeResult(
        method=method,
        condition=condition,
        seed=seed,
        success=bool(start >= 0 and not crashed),
        crashed=bool(crashed),
        crash_reason=env.crash_reason,
        settle_time_s=float((start + 1) * dt) if start >= 0 else math.nan,
        min_clearance_m=float(min_clr),
        rms_hold_error_m=math.nan if crashed else float(np.sqrt(np.mean(err[-w:] ** 2))),
        final_error_m=float(err[-1]),
        effort=float(np.mean((f**2).sum(axis=1))),
        action_jerk=float(np.mean(np.abs(np.diff(a_arr, axis=0)).sum(axis=1)))
        if len(a_arr) > 1
        else 0.0,
        planner_ms_mean=float(wall_ms.mean()),
        planner_ms_p95=float(np.percentile(wall_ms, 95)),
        steps=len(p),
    )
    traj = {
        "pos": p.astype(np.float32),
        "est_pos": np.asarray(est, dtype=np.float32),
        "vel": v.astype(np.float32),
        "wind": np.asarray(wind, dtype=np.float32),
        "action": a_arr.astype(np.float32),
    }
    return res, traj


# ---------------------------------------------------------------------------
# Parallel evaluation
# ---------------------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(model_path: str | None, mppi: dict, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    _WORKER["env"] = QuadrotorEnv()
    _WORKER["mppi"] = MPPIConfig(**mppi)
    if model_path is not None:
        from robot_world_models.quadrotor.world_model import load_model

        _WORKER["model"] = load_model(model_path)


def _run_task(task: tuple[str, str, int, float]) -> tuple[dict, dict[str, np.ndarray]]:
    method, condition, seed, time_limit = task
    env: QuadrotorEnv = _WORKER["env"]
    if method == "pid":
        pid = CascadedPID(env.rack.goal, env.rack.goal_yaw, env.params)
        times: list[float] = []

        def act(obs: np.ndarray) -> np.ndarray:
            t0 = time.perf_counter()
            a = pid.act(obs)
            times.append(time.perf_counter() - t0)
            return a

        res, traj = run_episode(env, act, method, condition, seed, time_limit, lambda: times[-1])
    else:
        planner = MPPIPlanner(
            _WORKER["model"], planner_config(method, _WORKER["mppi"]), env.params, env.rack, seed
        )
        res, traj = run_episode(
            env, planner.act, method, condition, seed, time_limit, lambda: planner.last_wall_s
        )
    return asdict(res), traj


def run_suite(
    methods: Sequence[str],
    conditions: Sequence[str],
    seeds: Sequence[int],
    model_path: str | None,
    mppi: MPPIConfig | None = None,
    workers: int = 4,
    threads_per_worker: int = 1,
    time_limit: float = 8.0,
    log: Callable[[str], None] | None = None,
) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    mppi = mppi or MPPIConfig()
    # Heaviest (ensemble planner) tasks first for better load balance.
    order = {"mppi_ens": 0, "mppi_ens_dob": 0, "mppi_single_dob": 1, "pid": 2}
    tasks = [
        (m, c, s, time_limit)
        for m in sorted(methods, key=lambda m: order.get(m, 0))
        for c in conditions
        for s in seeds
    ]
    needs_model = any(m != "pid" for m in methods)
    init_args = (model_path if needs_model else None, asdict(mppi), threads_per_worker)
    results: list[dict] = []
    trajs: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()

    def record(res: dict, traj: dict[str, np.ndarray]) -> None:
        results.append(res)
        key = f"{res['method']}/{res['condition']}/{res['seed']}"
        trajs[key] = traj
        if log is not None and len(results) % 20 == 0:
            log(f"  {len(results)}/{len(tasks)} episodes, {time.perf_counter() - t0:.0f} s")

    if workers <= 1:
        _init_worker(*init_args)
        for task in tasks:
            record(*_run_task(task))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            for res, traj in pool.imap_unordered(_run_task, tasks):
                record(res, traj)
    results.sort(
        key=lambda r: (methods.index(r["method"]), conditions.index(r["condition"]), r["seed"])
    )
    return results, trajs


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _nanmean(x: list[float]) -> float | None:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else None


def aggregate(results: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in results:
        out.setdefault(r["method"], {}).setdefault(r["condition"], {"_eps": []})["_eps"].append(r)
    for method, conds in out.items():
        for cond, slot in conds.items():
            eps = slot.pop("_eps")
            n = len(eps)
            k = sum(e["success"] for e in eps)
            lo, hi = wilson_interval(k, n)
            settle = [e["settle_time_s"] for e in eps if e["success"]]
            conds[cond] = {
                "episodes": n,
                "successes": k,
                "success_rate": k / n,
                "success_ci95": [lo, hi],
                "crashes": sum(e["crashed"] for e in eps),
                "crash_reasons": sorted({e["crash_reason"] for e in eps if e["crashed"]}),
                "settle_time_s_mean": _nanmean(settle),
                "settle_time_s_median": float(np.median(settle)) if settle else None,
                "min_clearance_m_min": float(min(e["min_clearance_m"] for e in eps)),
                "min_clearance_m_mean": float(np.mean([e["min_clearance_m"] for e in eps])),
                "rms_hold_error_m_mean": _nanmean([e["rms_hold_error_m"] for e in eps]),
                "final_error_m_median": float(np.median([e["final_error_m"] for e in eps])),
                "effort_mean": float(np.mean([e["effort"] for e in eps])),
                "action_jerk_mean": float(np.mean([e["action_jerk"] for e in eps])),
                "planner_ms_mean": float(np.mean([e["planner_ms_mean"] for e in eps])),
                "planner_ms_p95": float(np.max([e["planner_ms_p95"] for e in eps])),
            }
            out[method] = conds
    return out


SUMMARY_KEYS = (
    "experiment",
    "conditions",
    "methods",
    "seeds",
    "success_definition",
    "results",
    "config",
)

CSV_FIELDS = (
    "method",
    "condition",
    "episodes",
    "successes",
    "success_rate",
    "crashes",
    "settle_time_s_mean",
    "min_clearance_m_min",
    "min_clearance_m_mean",
    "rms_hold_error_m_mean",
    "final_error_m_median",
    "effort_mean",
    "action_jerk_mean",
    "planner_ms_mean",
    "planner_ms_p95",
)


def build_summary(
    results: list[dict],
    methods: Sequence[str],
    conditions: Sequence[str],
    seeds: Sequence[int],
    config: dict,
    extra: dict | None = None,
) -> dict:
    summary = {
        "experiment": "quadrotor_wm",
        "simulation_only": True,
        "conditions": list(conditions),
        "methods": list(methods),
        "method_labels": {m: METHOD_LABELS.get(m, m) for m in methods},
        "seeds": list(seeds),
        "success_definition": {
            "radius_m": SUCCESS_RADIUS,
            "speed_mps": SUCCESS_SPEED,
            "hold_s": HOLD_SECONDS,
            "no_crash": True,
            "rms_window_s": RMS_WINDOW_S,
        },
        "results": aggregate(results),
        "config": config,
    }
    if extra:
        summary.update(extra)
    return summary


def write_summary(summary: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False, default=_json_default)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for method, conds in summary["results"].items():
            for cond, row in conds.items():
                writer.writerow(
                    {
                        "method": method,
                        "condition": cond,
                        **{k: _fmt(row[k]) for k in CSV_FIELDS if k not in ("method", "condition")},
                    }
                )


def _fmt(v: object) -> object:
    if isinstance(v, float):
        return f"{v:.4g}"
    return "" if v is None else v


def _json_default(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


__all__ = ["CONDITIONS", "METHODS", "run_suite", "build_summary", "write_summary"]
