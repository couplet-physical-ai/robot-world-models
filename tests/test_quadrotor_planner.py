import numpy as np
import torch

from robot_world_models.quadrotor.env import QuadrotorEnv, make_scenario
from robot_world_models.quadrotor.planner import MPPIConfig, MPPIPlanner
from robot_world_models.quadrotor.world_model import ModelConfig, WorldModel


def test_planner_returns_finite_bounded_actions() -> None:
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = WorldModel(ModelConfig(members=3, hidden=16)).eval()
    env = QuadrotorEnv()
    obs = env.reset(make_scenario("start_near_rack", 0))
    for dob in (False, True):
        cfg = MPPIConfig(samples=16, horizon=5, members=3, dob=dob)
        planner = MPPIPlanner(model, cfg, seed=1)
        for _ in range(3):
            a = planner.act(obs)
            assert a.shape == (4,)
            assert np.all(np.isfinite(a)) and np.all(np.abs(a) <= 1.0)
            obs = env.step(a)
        assert planner.last_wall_s > 0
        assert torch.isfinite(planner.disturbance).all()


def test_clearance_barrier_prefers_staying_away_from_the_rack() -> None:
    model = WorldModel(ModelConfig(members=1, hidden=8)).eval()
    planner = MPPIPlanner(model, MPPIConfig(members=1))
    near = torch.tensor([[0.0, -0.3, 1.5]])
    far = torch.tensor([[0.0, -1.0, 1.5]])
    assert planner._clearance(near) < planner._clearance(far)
    assert abs(float(planner._clearance(far)) - 0.75) < 1e-6
