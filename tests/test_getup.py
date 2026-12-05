from duck_robot.env import DuckEnv, EnvConfig
from duck_robot.getup import is_upright, make_fall, run_getup

from .conftest import requires_model


@requires_model
def test_scripted_getup_recovers_one_fall() -> None:
    env = DuckEnv(EnvConfig(randomize=False, pushes=False, obs_noise=False, random_yaw=False))
    assert make_fall(env, 10_000)
    assert not is_upright(env)
    assert run_getup(env)
    assert is_upright(env)
