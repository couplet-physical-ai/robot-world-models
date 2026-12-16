import csv
import json

import torch

from robot_world_models.quadrotor.evaluate import (
    CSV_FIELDS,
    SUMMARY_KEYS,
    build_summary,
    hold_window,
    run_suite,
    write_summary,
)
from robot_world_models.quadrotor.planner import MPPIConfig
from robot_world_models.quadrotor.world_model import ModelConfig, WorldModel, save_model


def test_hold_window_needs_consecutive_steps() -> None:
    import numpy as np

    err = np.array([0.5, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1])
    speed = np.zeros(7)
    assert hold_window(err, speed, 3) == 4
    assert hold_window(err, speed, 4) == -1


def test_suite_produces_summary_schema(tmp_path) -> None:
    torch.manual_seed(0)
    model_path = str(tmp_path / "m.pt")
    save_model(WorldModel(ModelConfig(members=5, hidden=8)).eval(), model_path)
    methods = ["pid", "mppi_ens_dob", "mppi_single_dob"]
    conds = ["nominal", "start_near_rack"]
    seeds = [1, 2]
    results, trajs = run_suite(
        methods,
        conds,
        seeds,
        model_path,
        MPPIConfig(samples=8, horizon=3),
        workers=1,
        time_limit=0.3,
    )
    assert len(results) == len(methods) * len(conds) * len(seeds)
    assert len(trajs) == len(results)
    summary = build_summary(results, methods, conds, seeds, {"test": True})
    for key in SUMMARY_KEYS:
        assert key in summary
    row = summary["results"]["pid"]["nominal"]
    for key in ("success_rate", "crashes", "min_clearance_m_min", "planner_ms_mean", "effort_mean"):
        assert key in row
    write_summary(summary, str(tmp_path / "res"))
    loaded = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert loaded["methods"] == methods
    with open(tmp_path / "res" / "summary.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(methods) * len(conds)
    assert set(rows[0]) == set(CSV_FIELDS)
