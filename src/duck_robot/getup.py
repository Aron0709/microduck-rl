"""Scripted get-up after a fall.

* Face-down (prone): the neck pitches down hard so the head levers the trunk up (the head is the
  Microduck's "third limb"), then the legs fold under the trunk with flat feet, then everything
  blends back to HOME.
* Face-up (supine) or on the side: a two-keyframe roll-over manoeuvre turns the robot face-down,
  then the prone sequence runs.

The keyframes were found by search in simulation on nominal physics (``scripts/tune_getup.py``;
fall seeds 0-29, disjoint from the evaluation seeds) and frozen here; see
``results/getup_tuning.json``.
"""

from __future__ import annotations

import numpy as np

from duck_robot.env import DuckEnv
from duck_robot.model import HOME_Q

NECK, HEAD = 10, 11


def legs_target(hip: float, knee: float, ankle: float, neck: float, head: float) -> np.ndarray:
    """15-joint target with mirrored legs (right = -left in the Microduck convention)."""
    q = HOME_Q.copy()
    q[2:5] = [hip, knee, ankle]
    q[7:10] = [-hip, -knee, -ankle]
    q[NECK], q[HEAD] = neck, head
    return q


def prone_sequence(
    hip: float = -1.5, knee: float = 0.8, ankle_offset: float = 0.4, neck: float = -1.5
) -> list[tuple[np.ndarray, int]]:
    """(target, control steps) stages; the ankle keeps the foot flat plus ``ankle_offset``."""
    lever = HOME_Q.copy()
    lever[NECK], lever[HEAD] = neck, 0.0
    tuck = legs_target(hip, knee, -(hip + knee) + ankle_offset, neck, 0.0)
    return [(lever, 40), (tuck, 50), (HOME_Q.copy(), 40)]


# Roll-over keyframes (full 15-joint targets, our JOINT_NAMES order) from scripts/tune_getup.py.
ROLL_K1 = np.array(
    [0.159, 0.384, -0.048, -0.548, 1.068, -0.051, -0.384, -1.168, 0.318, -0.675,
     0.248, -0.463, 1.833, 0.148, 0.0]
)  # fmt: skip
ROLL_K2 = np.array(
    [0.066, 0.384, -0.349, 0.734, -0.73, 0.256, -0.054, 0.071, 0.729, -1.248,
     0.172, 1.315, 2.967, -0.436, 0.0]
)  # fmt: skip


def roll_sequence(
    k1: np.ndarray = ROLL_K1, k2: np.ndarray = ROLL_K2
) -> list[tuple[np.ndarray, int]]:
    return [(k1, 30), (k2, 30), (HOME_Q.copy(), 30)]


def play(env: DuckEnv, stages: list[tuple[np.ndarray, int]], smooth: bool = True) -> None:
    """Play keyframe stages; with ``smooth`` each target is reached by a cosine blend over 60%
    of the stage, otherwise it is applied as a step."""
    prev = env.data.qpos[env.qadr].copy()
    for target, n in stages:
        tgt = np.clip(target, env.jnt_low, env.jnt_high)
        for i in range(n):
            if smooth:
                u = min(1.0, (i + 1) / max(0.6 * n, 1.0))
                u = 0.5 - 0.5 * np.cos(np.pi * u)
                env.simulate((1 - u) * prev + u * tgt)
            else:
                env.simulate(tgt)
        prev = tgt


def is_upright(env: DuckEnv) -> bool:
    return bool(env.gravity_body()[2] < -0.9 and env.data.qpos[2] - env.ground_height() > 0.09)


def is_prone(env: DuckEnv) -> bool:
    return bool(env.gravity_body()[0] > 0.7)


def run_getup(env: DuckEnv, attempts: int = 2) -> bool:
    """Roll over if needed, run the prone get-up, then check the robot stays upright >= 0.5 s."""
    for _ in range(attempts):
        if not is_prone(env):
            play(env, roll_sequence(), smooth=False)
        if is_prone(env):
            play(env, prone_sequence())
        ok = 0
        for _ in range(50):
            env.simulate(HOME_Q)
            ok = ok + 1 if is_upright(env) else 0
        if ok >= 25:
            return True
    return False


def make_fall(env: DuckEnv, seed: int) -> bool:
    """Reset, stand 0.2 s, push hard (1.0-1.6 m/s, random direction), settle 1.5 s on HOME.

    Returns True if the robot ended up fallen."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(10):
        env.simulate(HOME_Q)
    ang = rng.uniform(-np.pi, np.pi)
    env.push(rng.uniform(1.0, 1.6) * np.array([np.cos(ang), np.sin(ang)]))
    for _ in range(75):
        env.simulate(HOME_Q)
    return not is_upright(env)
