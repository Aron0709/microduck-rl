import numpy as np

from duck_robot.actuator import ServoModel, default_params
from duck_robot.model import JOINT_NAMES

N = len(JOINT_NAMES)


def _servo(**kw: float) -> ServoModel:
    p = default_params()
    p.backlash[:] = kw.get("backlash", 0.0)
    p.latency_steps = int(kw.get("latency", 0))
    s = ServoModel(p)
    s.reset(np.zeros(N))
    return s


def test_pd_and_torque_limit() -> None:
    s = _servo()
    p = s.params
    tau = s.torque(np.full(N, 0.1), np.zeros(N), np.zeros(N))
    np.testing.assert_allclose(tau, p.kp * 0.1)
    tau = s.torque(np.full(N, 5.0), np.zeros(N), np.zeros(N))
    np.testing.assert_allclose(tau, p.tau_max)


def test_torque_speed_curve() -> None:
    s = _servo()
    p = s.params
    qd = 0.5 * p.vel_max
    tau = s.torque(np.full(N, 5.0), np.zeros(N), qd)
    np.testing.assert_allclose(tau, 0.5 * p.tau_max)  # pushing along the motion: derated
    tau = s.torque(np.full(N, -5.0), np.zeros(N), qd)
    np.testing.assert_allclose(tau, -p.tau_max)  # braking: full torque


def test_backlash_dead_band() -> None:
    s = _servo(backlash=0.04)
    tau = s.torque(np.full(N, 0.015), np.zeros(N), np.zeros(N))
    np.testing.assert_allclose(tau, 0.0)
    tau = s.torque(np.full(N, 0.03), np.zeros(N), np.zeros(N))
    np.testing.assert_allclose(tau, s.params.kp * 0.01, atol=1e-12)


def test_latency() -> None:
    s = _servo(latency=3)
    outs = [s.torque(np.full(N, 0.1), np.zeros(N), np.zeros(N))[0] for _ in range(5)]
    assert outs[:3] == [0.0, 0.0, 0.0]
    assert outs[3] > 0 and outs[4] > 0
