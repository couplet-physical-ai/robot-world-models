"""Quadrotor world-model experiment pipeline (simulation only).

    uv run python -m robot_world_models.quadrotor all --out runs/quadrotor_wm --seed 0

Stages: collect -> train -> eval -> plot. Raw data and checkpoints go under
``--out`` (gitignored); the small summary and plots go under ``--results``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np

from robot_world_models.quadrotor.env import CONDITIONS, QuadParams, RackGeometry
from robot_world_models.quadrotor.evaluate import (
    METHODS,
    build_summary,
    eval_seeds,
    run_suite,
    write_summary,
)
from robot_world_models.quadrotor.planner import MPPIConfig

QUICK_COLLECT = {
    "explore_episodes": 4,
    "explore_steps": 150,
    "task_episodes": 2,
    "test_explore_episodes": 1,
    "test_task_episodes": 1,
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paths(out: str) -> dict[str, str]:
    return {
        "train": os.path.join(out, "data", "train.npz"),
        "test": os.path.join(out, "data", "test.npz"),
        "collect_info": os.path.join(out, "data", "collect_info.json"),
        "model": os.path.join(out, "model", "ensemble.pt"),
        "train_info": os.path.join(out, "model", "train_info.json"),
        "pred_err": os.path.join(out, "model", "prediction_error.json"),
        "episodes": os.path.join(out, "eval", "episodes.jsonl"),
        "trajs": os.path.join(out, "eval", "trajectories.npz"),
        "summary": os.path.join(out, "eval", "summary.json"),
        "timing": os.path.join(out, "timing.json"),
    }


def _dump(obj: object, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


def _load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def _timing(out: str, stage: str, seconds: float) -> None:
    path = _paths(out)["timing"]
    t = _load(path) if os.path.exists(path) else {}
    t[stage] = round(seconds, 1)
    _dump(t, path)


def cmd_collect(args: argparse.Namespace) -> None:
    from robot_world_models.quadrotor.world_model import CollectConfig, collect_dataset

    p = _paths(args.out)
    cfg = CollectConfig(**QUICK_COLLECT) if args.quick else CollectConfig()
    _log(f"collect: {cfg}")
    t0 = time.perf_counter()
    train, test, info = collect_dataset(cfg, args.seed)
    os.makedirs(os.path.dirname(p["train"]), exist_ok=True)
    np.savez_compressed(p["train"], **train)
    np.savez_compressed(p["test"], **test)
    _dump(info, p["collect_info"])
    _timing(args.out, "collect", time.perf_counter() - t0)
    _log(f"collect: {info['train_env_steps']} train / {info['test_env_steps']} test env steps")


def cmd_train(args: argparse.Namespace) -> None:
    import torch

    from robot_world_models.quadrotor.world_model import (
        ModelConfig,
        TrainConfig,
        prediction_error,
        save_model,
        train_model,
    )

    torch.set_num_threads(args.threads)
    p = _paths(args.out)
    train = dict(np.load(p["train"]))
    test = dict(np.load(p["test"]))
    mcfg = ModelConfig(hidden=args.hidden)
    tcfg = TrainConfig(epochs=2 if args.quick else args.epochs)
    _log(f"train: {len(train['a'])} transitions, {mcfg}, {tcfg}")
    t0 = time.perf_counter()
    model, info = train_model(train, mcfg, tcfg, args.seed, log=True)
    os.makedirs(os.path.dirname(p["model"]), exist_ok=True)
    save_model(model, p["model"])
    _dump(info, p["train_info"])
    _timing(args.out, "train", time.perf_counter() - t0)
    horizon = 10 if args.quick else 50
    pe = prediction_error(model, test, horizon=horizon, seed=args.seed)
    # Also on the task-like (noisy-PID) held-out episodes only.
    n_explore = _load(p["collect_info"])["config"]["test_explore_episodes"]
    task = {k: v[test["episode"] >= n_explore] for k, v in test.items()}
    pe_task = prediction_error(model, task, horizon=horizon, seed=args.seed)
    _dump({"all_heldout": pe, "task_heldout": pe_task}, p["pred_err"])
    for h in (1, 5, 10, 25, 50):
        if h <= horizon:
            _log(
                f"  h={h:2d} pos {pe['pos_rmse_m'][h - 1]:.4f} m "
                f"(const-vel {pe['const_vel_pos_rmse_m'][h - 1]:.4f}) "
                f"att {pe['att_err_deg'][h - 1]:.2f} deg"
            )


def _mppi_config(args: argparse.Namespace) -> MPPIConfig:
    cfg = MPPIConfig(samples=args.samples, horizon=args.horizon)
    if args.quick:
        cfg = replace(cfg, samples=32, horizon=8)
    return cfg


def cmd_eval(args: argparse.Namespace) -> None:
    p = _paths(args.out)
    methods = args.methods
    conditions = args.conditions
    episodes = 1 if args.quick else args.episodes
    seeds = eval_seeds(args.seed, episodes)
    time_limit = 2.0 if args.quick else args.time_limit
    mppi = _mppi_config(args)
    _log(f"eval: {methods} x {conditions} x {len(seeds)} seeds, workers={args.workers}")
    t0 = time.perf_counter()
    results, trajs = run_suite(
        methods,
        conditions,
        seeds,
        p["model"] if os.path.exists(p["model"]) else None,
        mppi,
        workers=args.workers,
        time_limit=time_limit,
        log=_log,
    )
    eval_s = time.perf_counter() - t0
    os.makedirs(os.path.dirname(p["episodes"]), exist_ok=True)
    with open(p["episodes"], "w") as fh:
        for r in results:
            clean = {
                k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()
            }
            fh.write(json.dumps(clean) + "\n")
    flat: dict[str, Any] = {
        f"{key}/{name}": arr for key, d in trajs.items() for name, arr in d.items()
    }
    np.savez_compressed(p["trajs"], **flat)
    _timing(args.out, "eval", eval_s)

    extra: dict = {"host": {"machine": platform.machine(), "python": sys.version.split()[0]}}
    if os.path.exists(p["collect_info"]):
        ci = _load(p["collect_info"])
        extra["data_budget"] = {
            "train_env_steps": ci["train_env_steps"],
            "train_sim_seconds": ci["train_sim_seconds"],
            "test_env_steps": ci["test_env_steps"],
            "collect_wall_s": round(ci["collect_wall_s"], 1),
            "collect_config": ci["config"],
        }
    if os.path.exists(p["train_info"]):
        ti = _load(p["train_info"])
        extra["training"] = {
            "wall_s": round(ti["wall_s"], 1),
            "torch_threads": args.threads,
            "parameters": ti["parameters"],
            "model": ti["model"],
            "train": ti["train"],
            "final_train_loss": ti["history"]["train_loss"][-1],
            "final_val_loss": ti["history"]["val_loss"][-1],
        }
    if os.path.exists(p["pred_err"]):
        pe = _load(p["pred_err"])
        keep = (1, 5, 10, 25, 50)
        extra["prediction_error"] = {
            split: {
                f"h{h}": {
                    "pos_rmse_m": d["pos_rmse_m"][h - 1],
                    "const_vel_pos_rmse_m": d["const_vel_pos_rmse_m"][h - 1],
                    "vel_rmse_mps": d["vel_rmse_mps"][h - 1],
                    "att_err_deg": d["att_err_deg"][h - 1],
                    "ensemble_pos_std_m": d["ensemble_pos_std_m"][h - 1],
                }
                for h in keep
                if h <= len(d["pos_rmse_m"])
            }
            for split, d in pe.items()
        }
    if os.path.exists(p["timing"]):
        extra["runtime_s"] = _load(p["timing"])
    config = {
        "quad_params": asdict(QuadParams()),
        "rack": asdict(RackGeometry()),
        "mppi": asdict(mppi),
        "time_limit_s": time_limit,
        "eval_workers": args.workers,
        "threads_per_worker": 1,
        "quick": bool(args.quick),
    }
    summary = build_summary(results, methods, conditions, seeds, config, extra)
    _dump(summary, p["summary"])
    write_summary(summary, args.results)
    _log(f"eval: done in {eval_s:.0f} s -> {args.results}/summary.json")
    for m, conds in summary["results"].items():
        for c, r in conds.items():
            _log(
                f"  {m:16s} {c:16s} success {r['successes']:2d}/{r['episodes']}"
                f" crashes {r['crashes']} minclr {r['min_clearance_m_min']:.2f}"
                f" rms {r['rms_hold_error_m_mean'] or float('nan'):.3f}"
                f" ms {r['planner_ms_mean']:.1f}"
            )


def cmd_plot(args: argparse.Namespace) -> None:
    from robot_world_models.quadrotor.plots import make_all_plots

    paths = make_all_plots(args.out, args.results)
    for path in paths:
        _log(f"plot: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m robot_world_models.quadrotor", description=__doc__
    )
    parser.add_argument("stage", choices=["collect", "train", "eval", "plot", "all"])
    parser.add_argument("--out", default="runs/quadrotor_wm")
    parser.add_argument("--results", default="results/quadrotor_wm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=20, help="per condition per method")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4, help="torch threads for training")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--time-limit", type=float, default=8.0)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test configuration")
    args = parser.parse_args(argv)
    if args.workers > 4 or args.threads > 4:
        parser.error("worker and thread limits are capped at 4 to avoid CPU oversubscription")
    stages = ["collect", "train", "eval", "plot"] if args.stage == "all" else [args.stage]
    t0 = time.perf_counter()
    for stage in stages:
        {"collect": cmd_collect, "train": cmd_train, "eval": cmd_eval, "plot": cmd_plot}[stage](
            args
        )
    if args.stage == "all":
        _timing(args.out, "all", time.perf_counter() - t0)
        summary_path = os.path.join(args.results, "summary.json")
        if os.path.exists(summary_path):
            summary = _load(summary_path)
            summary["runtime_s"] = _load(_paths(args.out)["timing"])
            _dump(summary, summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
