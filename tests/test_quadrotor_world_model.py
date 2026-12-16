import numpy as np
import torch

from robot_world_models.quadrotor.world_model import (
    CollectConfig,
    ModelConfig,
    TrainConfig,
    collect_dataset,
    orthonormalize,
    prediction_error,
    train_model,
)

TINY = CollectConfig(
    explore_episodes=2,
    explore_steps=100,
    task_episodes=1,
    test_explore_episodes=1,
    test_task_episodes=1,
)


def test_tiny_ensemble_trains_and_loss_decreases() -> None:
    torch.set_num_threads(1)
    train, test, info = collect_dataset(TINY, seed=0)
    assert info["train_env_steps"] == len(train["a"]) > 200
    model, tinfo = train_model(
        train, ModelConfig(members=2, hidden=32), TrainConfig(epochs=4, batch_size=64), seed=0
    )
    hist = tinfo["history"]
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["val_loss"][-1] < hist["val_loss"][0]
    s = torch.as_tensor(test["s"][:8]).expand(2, -1, -1)
    a = torch.as_tensor(test["a"][:8]).expand(2, -1, -1)
    nxt = model.step(s, a)
    assert nxt.shape == (2, 8, 18) and torch.isfinite(nxt).all()
    pe = prediction_error(model, test, horizon=5, n_starts=10)
    assert len(pe["pos_rmse_m"]) == 5 and np.isfinite(pe["pos_rmse_m"]).all()


def test_orthonormalize_returns_rotations() -> None:
    r = torch.eye(3).reshape(9) + 0.05 * torch.randn(4, 9)
    q = orthonormalize(r).reshape(4, 3, 3)
    eye = torch.eye(3).expand(4, 3, 3)
    assert torch.allclose(q.transpose(1, 2) @ q, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(q), torch.ones(4), atol=1e-5)
