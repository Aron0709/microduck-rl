import numpy as np

from duck_robot.env import OBS_DIM, DuckEnv, EnvConfig

from .conftest import requires_model


@requires_model
def test_reset_step_shapes() -> None:
    env = DuckEnv(EnvConfig(terrain="rough"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert env.action_space.shape == (14,)
    obs, r, term, trunc, info = env.step(np.zeros(14))
    assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()
    assert np.isfinite(r)
    assert {"v_local", "head_err", "fallen"} <= set(info)


@requires_model
def test_reset_is_deterministic() -> None:
    env = DuckEnv(EnvConfig())
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    np.testing.assert_array_equal(a, b)


@requires_model
def test_smoke_rollout_and_push() -> None:
    env = DuckEnv(
        EnvConfig(randomize=False, pushes=False, obs_noise=False, fixed_command=(0, 0, 0))
    )
    env.reset(seed=0)
    for _ in range(20):
        _, _, term, _, _ = env.step(np.zeros(14))
        assert not term  # standing on the reference does not fall in 0.4 s
    v0 = env.data.qvel[0]
    env.push(np.array([0.3, 0.0]))
    assert abs(env.data.qvel[0] - v0 - 0.3) < 1e-9
