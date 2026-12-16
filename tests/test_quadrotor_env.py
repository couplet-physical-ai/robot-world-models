import numpy as np

from robot_world_models.quadrotor.env import (
    CONDITIONS,
    QuadrotorEnv,
    Scenario,
    make_scenario,
)


def _rollout(seed: int, condition: str, steps: int = 25) -> np.ndarray:
    env = QuadrotorEnv()
    obs = [env.reset(make_scenario(condition, seed))]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        obs.append(env.step(env.hover_action + 0.05 * rng.normal(size=4)))
    return np.asarray(obs)


def test_reset_and_step_are_deterministic_per_seed() -> None:
    for cond in ("wind_gusts", "sensor_noise"):
        a = _rollout(3, cond)
        b = _rollout(3, cond)
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(_rollout(3, "sensor_noise"), _rollout(4, "sensor_noise"))


def test_scenarios_cover_every_condition() -> None:
    for cond in CONDITIONS:
        sc = make_scenario(cond, 1)
        assert sc.condition == cond
    assert make_scenario("heavy_payload", 1).payload_scale == 1.2
    assert make_scenario("wind_gusts", 1).gusts
    assert make_scenario("sensor_noise", 1).obs_noise[0] > 0


def test_flying_into_the_rack_is_a_crash() -> None:
    env = QuadrotorEnv()
    sc = Scenario("crash", 0, np.array([0.0, -0.5, 1.5]), np.array([0.0, 3.0, 0.0]), np.pi / 2)
    env.reset(sc)
    assert env.clearance() > 0
    for _ in range(30):
        env.step(env.hover_action)
        if env.crashed:
            break
    assert env.crashed and env.crash_reason == "rack"
    assert env.clearance() < 0.05


def test_falling_onto_the_floor_is_a_crash() -> None:
    env = QuadrotorEnv(with_rack=False)
    env.reset(Scenario("fall", 0, np.array([0.0, 0.0, 0.5]), np.zeros(3), 0.0))
    for _ in range(50):
        env.step(np.array([-1.0, 0.0, 0.0, 0.0]))  # zero thrust
        if env.crashed:
            break
    assert env.crashed and env.crash_reason == "floor"
