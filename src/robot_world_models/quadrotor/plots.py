"""Result plots for the quadrotor world-model experiment (PNG, matplotlib Agg)."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from robot_world_models.quadrotor.env import RackGeometry  # noqa: E402

# Categorical slots in fixed order (validated reference palette, light mode).
METHOD_COLORS = {
    "pid": "#2a78d6",
    "mppi_ens": "#eb6834",
    "mppi_ens_dob": "#1baf7a",
    "mppi_single_dob": "#eda100",
}
GRID = {"color": "#d9d8d2", "linewidth": 0.6}
INK = "#2b2b29"
MUTED = "#6f6e69"


def _style(ax: Axes) -> None:
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)


def _load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def plot_success_clearance(summary: dict, path: str) -> None:
    methods = summary["methods"]
    conds = summary["conditions"]
    labels = summary.get("method_labels", {})
    res = summary["results"]
    x = np.arange(len(conds))
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    panels = [
        ("success_rate", "Success rate", "fraction of episodes (95 % Wilson CI)"),
        (
            "min_clearance_m_mean",
            "Rack clearance",
            "min clearance per episode, m (bar = mean, dot = worst)",
        ),
        ("rms_hold_error_m_mean", "Hold accuracy", "RMS position error, final 3 s (m)"),
    ]
    for ax, (key, title, ylabel) in zip(axes, panels, strict=True):
        for i, m in enumerate(methods):
            vals = np.array(
                [res[m][c][key] if res[m][c][key] is not None else np.nan for c in conds]
            )
            pos = x - 0.4 + width * (i + 0.5)
            color = METHOD_COLORS.get(m, MUTED)
            kw: dict = {}
            if key == "success_rate":
                ci = np.array([res[m][c]["success_ci95"] for c in conds])
                kw["yerr"] = np.vstack([vals - ci[:, 0], ci[:, 1] - vals])
                kw["error_kw"] = {"ecolor": MUTED, "elinewidth": 1, "capsize": 2}
            ax.bar(pos, vals, width * 0.9, color=color, label=labels.get(m, m), **kw)
            if key == "success_rate":
                for xp, c in zip(pos, conds, strict=True):
                    crashes = res[m][c]["crashes"]
                    if crashes:
                        ax.text(
                            xp,
                            0.02,
                            f"{crashes}x",
                            ha="center",
                            va="bottom",
                            fontsize=7,
                            color="white",
                            rotation=90,
                        )
            if key == "min_clearance_m_mean":
                worst = [res[m][c]["min_clearance_m_min"] for c in conds]
                ax.scatter(
                    pos, worst, s=18, color=INK, zorder=3, label="worst episode" if i == 0 else None
                )
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in conds], fontsize=9)
        ax.set_title(title, color=INK, fontsize=12)
        ax.set_ylabel(ylabel, color=INK)
        ax.set_xlabel("condition", color=INK)
        _style(ax)
        if key == "success_rate":
            ax.set_ylim(0, 1.05)
        if key == "min_clearance_m_mean":
            ax.axhline(0.0, color="#c22a2a", linewidth=1.2, linestyle="--")
            ax.text(
                len(conds) - 0.5,
                0.01,
                "contact",
                color="#c22a2a",
                ha="right",
                va="bottom",
                fontsize=8,
            )
    n = summary["results"][methods[0]][conds[0]]["episodes"]
    fig.suptitle(
        f"Quadrotor tag-standoff task: {n} seeded episodes per condition per method"
        " (white 'Nx' = crashes)",
        color=INK,
        fontsize=13,
    )
    handles, lbls = axes[1].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(methods) + 1, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_prediction_error(pred: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    split_style = {"all_heldout": "-", "task_heldout": "--"}
    split_name = {
        "all_heldout": "all held-out (exploration + task)",
        "task_heldout": "task-like held-out",
    }
    for split, d in pred.items():
        t = np.asarray(d["horizon_steps"]) * d["dt"]
        ls = split_style.get(split, "-")
        ax = axes[0]
        ax.plot(
            t,
            d["pos_rmse_m"],
            ls,
            color="#eb6834",
            lw=2,
            label=f"ensemble mean, {split_name[split]}",
        )
        ax.plot(
            t,
            d["const_vel_pos_rmse_m"],
            ls,
            color=MUTED,
            lw=1.5,
            label=f"constant-velocity baseline, {split_name[split]}",
        )
        if split == "all_heldout":
            for j, mem in enumerate(d["member_pos_rmse_m"]):
                ax.plot(
                    t,
                    mem,
                    "-",
                    color="#eb6834",
                    lw=0.6,
                    alpha=0.4,
                    label="individual members" if j == 0 else None,
                )
            ax.plot(
                t,
                d["ensemble_pos_std_m"],
                ":",
                color="#2a78d6",
                lw=1.5,
                label="ensemble spread (std)",
            )
        axes[1].plot(t, d["vel_rmse_mps"], ls, color="#eb6834", lw=2, label=split_name[split])
        axes[2].plot(t, d["att_err_deg"], ls, color="#eb6834", lw=2, label=split_name[split])
    axes[0].set_yscale("log")
    axes[0].set_title("Position error vs open-loop horizon", color=INK)
    axes[0].set_ylabel("RMS position error (m, log)", color=INK)
    axes[1].set_title("Velocity error vs horizon", color=INK)
    axes[1].set_ylabel("RMS velocity error (m/s)", color=INK)
    axes[2].set_title("Attitude error vs horizon", color=INK)
    axes[2].set_ylabel("RMS geodesic attitude error (deg)", color=INK)
    for ax in axes:
        ax.set_xlabel("prediction horizon (s) at 50 Hz", color=INK)
        ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
        _style(ax)
        ax.legend(fontsize=7, frameon=False)
    axes[1].text(
        0.51, axes[1].get_ylim()[1] * 0.95, "planner horizon", fontsize=8, color=MUTED, va="top"
    )
    fig.suptitle(
        "World-model open-loop prediction error on held-out rollouts (recorded actions)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training_curve(info: dict, path: str) -> None:
    h = info["history"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ep = np.asarray(h["epoch"])
    members = np.asarray(h["val_loss_members"])
    for j in range(members.shape[1]):
        ax.plot(
            ep,
            members[:, j],
            color="#1baf7a",
            lw=0.7,
            alpha=0.5,
            label="validation, per member" if j == 0 else None,
        )
    ax.plot(
        ep,
        h["train_loss"],
        color="#2a78d6",
        lw=2,
        label="train (bootstrap batches, mean of members)",
    )
    ax.plot(ep, h["val_loss"], color="#1baf7a", lw=2, label="validation (held-out episodes, mean)")
    ax.set_yscale("log")
    ax.set_xlabel("epoch", color=INK)
    ax.set_ylabel("MSE of normalised one-step delta (log)", color=INK)
    m = info["model"]
    ax.set_title(
        f"Ensemble training: {m['members']} x MLP {m['layers']}x{m['hidden']}, "
        f"{info['train_transitions']} transitions, {info['wall_s']:.0f} s on CPU",
        color=INK,
        fontsize=11,
    )
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_trajectories(
    summary: dict, trajs: dict[str, np.ndarray], path: str, seed_index: int = 0
) -> None:
    rack = RackGeometry()
    conds = summary["conditions"]
    methods = summary["methods"]
    labels = summary.get("method_labels", {})
    seed = summary["seeds"][seed_index]
    fig, axes = plt.subplots(2, len(conds), figsize=(4.2 * len(conds), 8.4))
    axes = np.atleast_2d(axes)
    goal = rack.goal
    c, hs = np.asarray(rack.center), np.asarray(rack.half_size)
    for j, cond in enumerate(conds):
        top, side = axes[0, j], axes[1, j]
        top.add_patch(
            Rectangle(
                (c[0] - hs[0], c[1] - hs[1]),
                2 * hs[0],
                2 * hs[1],
                color="#b58a4c",
                alpha=0.6,
                label="rack",
            )
        )
        side.add_patch(
            Rectangle(
                (c[1] - hs[1], c[2] - hs[2]), 2 * hs[1], 2 * hs[2], color="#b58a4c", alpha=0.6
            )
        )
        for i, m in enumerate(methods):
            key = f"{m}/{cond}/{seed}"
            if f"{key}/pos" not in trajs:
                continue
            p = trajs[f"{key}/pos"]
            col = METHOD_COLORS.get(m, MUTED)
            top.plot(p[:, 0], p[:, 1], color=col, lw=1.6, label=labels.get(m, m))
            side.plot(p[:, 1], p[:, 2], color=col, lw=1.6)
            top.plot(p[0, 0], p[0, 1], "o", color=INK, ms=4)
            side.plot(p[0, 1], p[0, 2], "o", color=INK, ms=4)
            if p.shape[0] and i == 0:
                w = trajs[f"{key}/wind"]
                mag = np.linalg.norm(w[:, :2], axis=1)
                idx = np.flatnonzero(mag > 0.4)[::12]
                if idx.size:
                    top.quiver(
                        p[idx, 0],
                        p[idx, 1],
                        w[idx, 0],
                        w[idx, 1],
                        color="#c22a2a",
                        angles="xy",
                        scale_units="xy",
                        scale=2.5,
                        width=0.006,
                        label="wind force (1 N = 0.4 m)",
                    )
        for ax in (top, side):
            ax.plot([], [])
        top.plot(goal[0], goal[1], "*", color=INK, ms=12, label="standoff goal")
        side.plot(goal[1], goal[2], "*", color=INK, ms=12)
        top.plot(rack.tag_pos[0], rack.tag_pos[1], "s", color="black", ms=6, label="AprilTag")
        side.plot(rack.tag_pos[1], rack.tag_pos[2], "s", color="black", ms=6)
        top.set_xlim(-2.2, 2.2)
        top.set_ylim(-3.6, 0.7)
        side.set_xlim(-3.6, 0.7)
        side.set_ylim(0, 3.0)
        top.set_aspect("equal")
        side.set_aspect("equal")
        top.set_title(f"{cond} (seed {seed}): top-down", color=INK, fontsize=10)
        side.set_title("side view", color=INK, fontsize=10)
        top.set_xlabel("x (m, along the rack face)", color=INK)
        top.set_ylabel("y (m, toward rack)", color=INK)
        side.set_xlabel("y (m, toward rack)", color=INK)
        side.set_ylabel("z (m, height)", color=INK)
        _style(top)
        _style(side)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    for ax in axes[0, 1:]:
        for h, lb in zip(*ax.get_legend_handles_labels(), strict=True):
            if lb not in lbls:
                handles.append(h)
                lbls.append(lb)
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(
        "Example trajectories (true state; dot = start,"
        " star = tag-reading standoff 1 m in front of the tag)",
        color=INK,
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_all_plots(out: str, results: str) -> list[str]:
    os.makedirs(results, exist_ok=True)
    written = []
    summary_path = os.path.join(results, "summary.json")
    if os.path.exists(summary_path):
        summary = _load(summary_path)
        p = os.path.join(results, "success_clearance.png")
        plot_success_clearance(summary, p)
        written.append(p)
        tpath = os.path.join(out, "eval", "trajectories.npz")
        if os.path.exists(tpath):
            trajs = dict(np.load(tpath))
            p = os.path.join(results, "trajectories.png")
            plot_trajectories(summary, trajs, p)
            written.append(p)
    pe = os.path.join(out, "model", "prediction_error.json")
    if os.path.exists(pe):
        p = os.path.join(results, "prediction_error.png")
        plot_prediction_error(_load(pe), p)
        written.append(p)
    ti = os.path.join(out, "model", "train_info.json")
    if os.path.exists(ti):
        p = os.path.join(results, "training_curve.png")
        plot_training_curve(_load(ti), p)
        written.append(p)
    return written
