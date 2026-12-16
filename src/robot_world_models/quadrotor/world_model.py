"""PETS-style world model: a bootstrapped ensemble of small deterministic MLPs.

Each member maps ``(velocity, rotation, body rates, action)`` to the normalised
one-step state delta (position is excluded from the input because free-flight
dynamics are translation invariant; the rack is handled by the planner's cost,
not by the model). Members are trained on bootstrap resamples of the same data
and differ in initialisation and minibatch order, so their disagreement is an
(uncalibrated) epistemic-uncertainty signal.

Also here: the exploration data collector and the open-loop multi-step
prediction-error evaluation.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from robot_world_models.quadrotor.env import (
    ACTION_DIM,
    STATE_DIM,
    QuadParams,
    QuadrotorEnv,
    Scenario,
    make_scenario,
)
from robot_world_models.quadrotor.pid import CascadedPID, PIDGains

IN_DIM = STATE_DIM - 3 + ACTION_DIM  # velocity, rotation, rates, action
CONTROL_DT = QuadParams().control_dt


# ----------------------------------------------------------------------------
# Data collection
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class CollectConfig:
    explore_episodes: int = 120  # free-flight exploration (no rack, high up)
    explore_steps: int = 500  # 10 s each at 50 Hz
    task_episodes: int = 60  # noisy-PID task rollouts in the rack world
    test_explore_episodes: int = 12  # held-out, different seeds
    test_task_episodes: int = 8


def _ou(rng: np.random.Generator, prev: np.ndarray, sigma: np.ndarray, theta: float) -> np.ndarray:
    """Ornstein-Uhlenbeck step: temporally correlated exploration noise."""
    return prev - theta * prev + sigma * math.sqrt(2 * theta) * rng.normal(size=prev.shape)


def _tilt(state: np.ndarray) -> float:
    return math.acos(float(np.clip(state[14], -1.0, 1.0)))  # R[2,2] = cos(tilt)


def explore_episode(env: QuadrotorEnv, seed: int, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Mixed exploration in free space: noisy PID to random waypoints with
    random speed limits, interleaved with smooth random-action segments that
    hand back to the PID if the attitude or rates grow too large."""
    rng = np.random.default_rng([seed, 31])
    start = np.array([0.0, 0.0, 30.0])
    sc = Scenario(
        "explore", seed, start, rng.normal(0, 0.5, 3), float(rng.uniform(-math.pi, math.pi))
    )
    sc.time_limit = steps * env.params.control_dt + 1.0
    obs = env.reset(sc)
    hover = env.hover_action
    states = [obs]
    actions = []
    noise = np.zeros(4)
    mode = "pid"
    seg_left = 0
    pid = CascadedPID(start, 0.0, env.params)
    sigma = np.zeros(4)
    for _ in range(steps):
        if seg_left <= 0:
            seg_left = int(rng.integers(25, 76))
            mode = "random" if rng.random() < 0.35 else "pid"
            if mode == "pid":
                wp = obs[0:3] + rng.uniform([-3, -3, -1.5], [3, 3, 1.5])
                gains = PIDGains(max_vel_xy=float(rng.uniform(0.5, 3.0)))
                pid = CascadedPID(wp, float(rng.uniform(-math.pi, math.pi)), env.params, gains)
                sigma = rng.uniform(0.0, 0.4) * np.array([0.5, 1.0, 1.0, 1.0])
            else:
                sigma = np.array([0.25, 0.5, 0.5, 0.5]) * rng.uniform(0.3, 1.0)
        seg_left -= 1
        if mode == "random" and (_tilt(obs) > math.radians(55) or np.abs(obs[15:18]).max() > 5):
            mode = "pid"
            pid = CascadedPID(obs[0:3], float(rng.uniform(-math.pi, math.pi)), env.params)
            sigma = np.zeros(4)
        noise = _ou(rng, noise, sigma, 0.3)
        base = pid.act(obs) if mode == "pid" else hover
        a = np.clip(base + noise, -1.0, 1.0)
        obs = env.step(a)
        actions.append(a)
        states.append(obs)
        if env.crashed:
            break
    return np.asarray(states), np.asarray(actions)


def task_episode(env: QuadrotorEnv, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Noisy cascaded-PID rollout of the actual task (nominal dynamics)."""
    rng = np.random.default_rng([seed, 37])
    cond = "start_near_rack" if rng.random() < 0.3 else "nominal"
    sc = make_scenario(cond, seed)
    obs = env.reset(sc)
    pid = CascadedPID(env.rack.goal, env.rack.goal_yaw, env.params)
    sigma = rng.uniform(0.05, 0.3) * np.array([0.5, 1.0, 1.0, 1.0])
    noise = np.zeros(4)
    states = [obs]
    actions = []
    while not env.time_up:
        noise = _ou(rng, noise, sigma, 0.3)
        a = np.clip(pid.act(obs) + noise, -1.0, 1.0)
        obs = env.step(a)
        if env.crashed:  # drop the contact transition: the model is free-flight only
            break
        actions.append(a)
        states.append(obs)
    return np.asarray(states), np.asarray(actions)


def _flatten(episodes: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    s, a, s2, ep, t = [], [], [], [], []
    for i, (states, actions) in enumerate(episodes):
        n = len(actions)
        if n == 0:
            continue
        s.append(states[:n])
        a.append(actions)
        s2.append(states[1 : n + 1])
        ep.append(np.full(n, i))
        t.append(np.arange(n))
    return {
        "s": np.concatenate(s).astype(np.float32),
        "a": np.concatenate(a).astype(np.float32),
        "s_next": np.concatenate(s2).astype(np.float32),
        "episode": np.concatenate(ep).astype(np.int32),
        "t": np.concatenate(t).astype(np.int32),
    }


def collect_dataset(cfg: CollectConfig, seed: int) -> tuple[dict, dict, dict]:
    """Returns (train, test, info). Seeds are disjoint from evaluation seeds."""
    t0 = time.perf_counter()
    free = QuadrotorEnv(with_rack=False)
    rack = QuadrotorEnv()
    base = 100_000 + 10_000 * seed

    def run(n_explore: int, n_task: int, offset: int) -> list:
        eps = [
            explore_episode(free, base + offset + i, cfg.explore_steps) for i in range(n_explore)
        ]
        eps += [task_episode(rack, base + offset + 5000 + i) for i in range(n_task)]
        return eps

    train = _flatten(run(cfg.explore_episodes, cfg.task_episodes, 0))
    test = _flatten(run(cfg.test_explore_episodes, cfg.test_task_episodes, 2500))
    info = {
        "config": asdict(cfg),
        "train_env_steps": len(train["a"]),
        "test_env_steps": len(test["a"]),
        "train_sim_seconds": len(train["a"]) * free.params.control_dt,
        "collect_wall_s": time.perf_counter() - t0,
        "seed_base": base,
    }
    return train, test, info


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class EnsembleLinear(nn.Module):
    def __init__(self, members: int, n_in: int, n_out: int) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(members, n_in, n_out).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, n_out).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [E, B, n_in]
        return torch.baddbmm(self.bias, x, self.weight)


@dataclass(frozen=True)
class ModelConfig:
    members: int = 5
    hidden: int = 128
    layers: int = 2


class EnsembleMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dims = [IN_DIM] + [cfg.hidden] * cfg.layers + [STATE_DIM]
        self.layers = nn.ModuleList(
            EnsembleLinear(cfg.members, a, b) for a, b in zip(dims[:-1], dims[1:], strict=True)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x


def orthonormalize(rot_flat: torch.Tensor) -> torch.Tensor:
    """Project flattened (row-major) 3x3 matrices back onto SO(3) by
    Gram-Schmidt on the first two columns."""
    r = rot_flat.reshape(*rot_flat.shape[:-1], 3, 3)
    c0 = r[..., :, 0]
    c0 = c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c1 = r[..., :, 1]
    c1 = c1 - (c0 * c1).sum(-1, keepdim=True) * c0
    c1 = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    c2 = torch.linalg.cross(c0, c1, dim=-1)
    return torch.stack([c0, c1, c2], dim=-1).reshape(rot_flat.shape)


class WorldModel(nn.Module):
    """Ensemble + normalisers; ``step`` advances raw (unnormalised) states."""

    in_mean: torch.Tensor
    in_std: torch.Tensor
    out_mean: torch.Tensor
    out_std: torch.Tensor

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.net = EnsembleMLP(cfg)
        self.register_buffer("in_mean", torch.zeros(IN_DIM))
        self.register_buffer("in_std", torch.ones(IN_DIM))
        self.register_buffer("out_mean", torch.zeros(STATE_DIM))
        self.register_buffer("out_std", torch.ones(STATE_DIM))

    def set_normalizers(self, data: dict[str, np.ndarray]) -> None:
        x = features(data["s"], data["a"])
        d = targets(data["s"], data["s_next"])
        self.in_mean.copy_(torch.as_tensor(x.mean(0)))
        self.in_std.copy_(torch.as_tensor(np.maximum(x.std(0), 1e-3)))
        self.out_mean.copy_(torch.as_tensor(d.mean(0)))
        self.out_std.copy_(torch.as_tensor(np.maximum(d.std(0), 1e-5)))

    def forward_normalized(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.in_mean) / self.in_std)

    def step(self, s: torch.Tensor, a: torch.Tensor, members: slice | None = None) -> torch.Tensor:
        """s [E', B, 18], a [E', B, 4] -> next state [E', B, 18]. ``members``
        selects a contiguous subset of the ensemble (E' members)."""
        x = torch.cat([s[..., 3:], a], dim=-1)
        xn = (x - self.in_mean) / self.in_std
        layers = list(self.net.layers)
        sl = members if members is not None else slice(None)
        idx = range(self.cfg.members)[sl]
        assert len(idx) == xn.shape[0], "state batch must have one row per selected member"
        for i, layer in enumerate(layers):
            assert isinstance(layer, EnsembleLinear)
            # A per-member loop of plain matmuls is ~3x faster than bmm/baddbmm
            # for these thin layers on the ARM64 CPU (measured, torch 2.15).
            xn = torch.stack(
                [torch.addmm(layer.bias[m], xn[j], layer.weight[m]) for j, m in enumerate(idx)]
            )
            if i < len(layers) - 1:
                xn = torch.nn.functional.silu(xn)
        nxt = s + xn * self.out_std + self.out_mean
        nxt = torch.cat([nxt[..., 0:3] + s[..., 3:6] * CONTROL_DT, nxt[..., 3:]], dim=-1)
        return torch.cat([nxt[..., :6], orthonormalize(nxt[..., 6:15]), nxt[..., 15:]], dim=-1)


def features(s: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.concatenate([s[:, 3:], a], axis=1).astype(np.float32)


def targets(s: np.ndarray, s_next: np.ndarray, dt: float = CONTROL_DT) -> np.ndarray:
    """One-step delta with a kinematic prior on position: the network only
    predicts ``dp - v * dt`` (the acceleration part), not the full dp."""
    d = (s_next - s).astype(np.float32)
    d[:, 0:3] -= s[:, 3:6] * dt
    return d


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    val_fraction: float = 0.1


def train_model(
    data: dict[str, np.ndarray],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    seed: int,
    log: bool = False,
) -> tuple[WorldModel, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Hold out whole episodes for validation so it is not leaked by adjacency.
    episodes = np.unique(data["episode"])
    val_eps = rng.choice(
        episodes, size=max(1, int(len(episodes) * train_cfg.val_fraction)), replace=False
    )
    val_mask = np.isin(data["episode"], val_eps)
    tr_idx = np.flatnonzero(~val_mask)
    va_idx = np.flatnonzero(val_mask)
    model = WorldModel(model_cfg)
    model.set_normalizers({k: v[tr_idx] for k, v in data.items()})
    x_all = torch.as_tensor(features(data["s"], data["a"]))
    y_all = torch.as_tensor(targets(data["s"], data["s_next"]))
    y_all = (y_all - model.out_mean) / model.out_std
    e = model_cfg.members
    # Bootstrap resample per member.
    boot = np.stack([rng.choice(tr_idx, size=len(tr_idx), replace=True) for _ in range(e)])
    opt = torch.optim.Adam(
        model.net.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    steps_per_epoch = max(1, len(tr_idx) // train_cfg.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=train_cfg.epochs * steps_per_epoch
    )
    x_va = x_all[va_idx].unsqueeze(0).expand(e, -1, -1)
    y_va = y_all[va_idx]
    history: dict[str, list] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_loss_members": [],
    }
    t0 = time.perf_counter()
    for epoch in range(train_cfg.epochs):
        perm = np.stack([rng.permutation(boot[m]) for m in range(e)])
        model.train()
        total = 0.0
        for b in range(steps_per_epoch):
            idx = torch.as_tensor(
                perm[:, b * train_cfg.batch_size : (b + 1) * train_cfg.batch_size]
            )
            pred = model.forward_normalized(x_all[idx])
            loss = ((pred - y_all[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach())
        model.eval()
        with torch.no_grad():
            va = ((model.forward_normalized(x_va) - y_va) ** 2).mean(dim=(1, 2))
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(total / steps_per_epoch)
        history["val_loss"].append(float(va.mean()))
        history["val_loss_members"].append([float(v) for v in va])
        if log:
            tl = total / steps_per_epoch
            print(f"epoch {epoch + 1:3d}  train {tl:.5f}  val {float(va.mean()):.5f}", flush=True)
    info = {
        "model": asdict(model_cfg),
        "train": asdict(train_cfg),
        "train_transitions": len(tr_idx),
        "val_transitions": len(va_idx),
        "wall_s": time.perf_counter() - t0,
        "parameters": sum(p.numel() for p in model.net.parameters()),
        "history": history,
    }
    return model, info


def save_model(model: WorldModel, path: str) -> None:
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict()}, path)


def load_model(path: str) -> WorldModel:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = WorldModel(ModelConfig(**blob["cfg"]))
    model.load_state_dict(blob["state"])
    model.eval()
    return model


# ----------------------------------------------------------------------------
# Open-loop multi-step prediction error
# ----------------------------------------------------------------------------
def _rot_angle(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Geodesic angle (rad) between batches of flattened rotation matrices."""
    a = r1.reshape(*r1.shape[:-1], 3, 3)
    b = r2.reshape(*r2.shape[:-1], 3, 3)
    tr = np.einsum("...ij,...ij->...", a, b)
    return np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))


def prediction_error(
    model: WorldModel,
    data: dict[str, np.ndarray],
    horizon: int = 50,
    n_starts: int = 400,
    seed: int = 0,
) -> dict:
    """Open-loop rollouts from held-out start states using the recorded
    actions. Reports RMSE vs horizon for the ensemble mean, each member and a
    constant-velocity baseline."""
    ep, t = data["episode"], data["t"]
    n = len(t)
    ok = np.zeros(n, dtype=bool)
    end = np.arange(n) + horizon - 1
    valid = end < n
    ok[valid] = (ep[end[valid]] == ep[valid]) & (t[end[valid]] == t[valid] + horizon - 1)
    starts = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    starts = rng.choice(starts, size=min(n_starts, len(starts)), replace=False)
    idx = starts[:, None] + np.arange(horizon)[None, :]  # [N, H]
    actions = torch.as_tensor(data["a"][idx])  # [N, H, 4]
    truth = data["s_next"][idx]  # [N, H, 18]
    e = model.cfg.members
    s = torch.as_tensor(data["s"][starts]).unsqueeze(0).expand(e, -1, -1).contiguous()
    preds = []
    with torch.no_grad():
        for h in range(horizon):
            a = actions[:, h].unsqueeze(0).expand(e, -1, -1)
            s = model.step(s, a)
            preds.append(s.numpy())
    pred = np.stack(preds, axis=2)  # [E, N, H, 18]
    mean = pred.mean(0)
    mean[..., 6:15] = orthonormalize(torch.as_tensor(mean[..., 6:15])).numpy()
    s0 = data["s"][starts]
    dt = 0.02
    steps = np.arange(1, horizon + 1)
    cv_pos = s0[:, None, 0:3] + s0[:, None, 3:6] * dt * steps[None, :, None]

    def rmse(x: np.ndarray, y: np.ndarray) -> list[float]:
        return np.sqrt(((x - y) ** 2).sum(-1).mean(0)).tolist()

    out = {
        "horizon_steps": steps.tolist(),
        "dt": dt,
        "n_starts": len(starts),
        "pos_rmse_m": rmse(mean[..., 0:3], truth[..., 0:3]),
        "vel_rmse_mps": rmse(mean[..., 3:6], truth[..., 3:6]),
        "att_err_deg": np.degrees(
            np.sqrt((_rot_angle(mean[..., 6:15], truth[..., 6:15]) ** 2).mean(0))
        ).tolist(),
        "rate_rmse_radps": rmse(mean[..., 15:18], truth[..., 15:18]),
        "member_pos_rmse_m": [rmse(pred[m][..., 0:3], truth[..., 0:3]) for m in range(e)],
        "const_vel_pos_rmse_m": rmse(cv_pos, truth[..., 0:3]),
        "ensemble_pos_std_m": np.sqrt((pred[..., 0:3].var(0).sum(-1)).mean(0)).tolist(),
    }
    return out
