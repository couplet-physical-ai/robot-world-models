import numpy as np

from robot_world_models.quadrotor.env import QuadrotorEnv, Scenario
from robot_world_models.quadrotor.pid import CascadedPID


def test_pid_hovers_in_nominal_conditions() -> None:
    env = QuadrotorEnv()
    start = np.array([0.5, -2.0, 1.2])
    obs = env.reset(Scenario("hover", 0, start, np.zeros(3), np.pi / 2 + 0.3))
    goal = np.array([0.0, -1.8, 1.5])
    pid = CascadedPID(goal, np.pi / 2, env.params)
    for _ in range(150):  # 3 s
        obs = env.step(pid.act(obs))
    s = env.true_state()
    assert not env.crashed
    assert np.linalg.norm(s[0:3] - goal) < 0.05
    assert np.linalg.norm(s[3:6]) < 0.05
