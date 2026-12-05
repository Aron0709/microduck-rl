"""Search used to design the scripted get-up (results -> results/getup_tuning.json).

1. Prone: neck lever (-1.5 rad) then a grid over the leg tuck (hip, knee, ankle offset, neck,
   rise time) - success = upright for >= 0.5 s at the end.
2. Supine/side: seeded random search over two full-body roll-over keyframes, scored by how
   face-down the trunk ends (gravity x-component in the trunk frame).

Falls come from duck_robot.getup.make_fall with seeds 0..29 (evaluation uses seeds >= 10000).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from duck_robot.env import DuckEnv, EnvConfig
from duck_robot.getup import is_upright, make_fall, play, prone_sequence, roll_sequence
from duck_robot.model import HOME_Q

State = tuple[np.ndarray, np.ndarray]


def main() -> None:
    env = DuckEnv(EnvConfig(randomize=False, pushes=False, obs_noise=False, random_yaw=False))
    states: dict[str, list[State]] = {"prone": [], "supine": []}
    for s in range(30):
        if make_fall(env, s):
            side = "prone" if env.gravity_body()[0] > 0 else "supine"
            states[side].append((env.data.qpos.copy(), env.data.qvel.copy()))
    print({k: len(v) for k, v in states.items()}, flush=True)

    def load(st: State) -> None:
        env.data.qpos[:], env.data.qvel[:] = st
        mujoco.mj_forward(env.model, env.data)
        env.servo.reset(env.data.qpos[env.qadr].copy())

    def stands() -> bool:
        ok = 0
        for _ in range(50):
            env.simulate(HOME_Q)
            ok = ok + 1 if is_upright(env) else 0
        return ok >= 25

    # 1. prone grid (first 5 prone falls), then validate the winner on all prone falls
    grid = []
    for hip, knee, off, neck in itertools.product(
        [-1.5, -1.2, -0.9], [0.4, 0.8, 1.2, 1.6], [-0.4, 0.0, 0.4], [-1.5, -0.7]
    ):
        score = 0
        for st in states["prone"][:5]:
            load(st)
            play(env, prone_sequence(hip, knee, off, neck))
            score += stands()
        grid.append((score, hip, knee, off, neck))
    grid.sort(key=lambda r: -r[0])
    _, hip, knee, off, neck = grid[0]
    prone_ok = 0
    for st in states["prone"]:
        load(st)
        play(env, prone_sequence(hip, knee, off, neck))
        prone_ok += stands()
    print("prone best", grid[0], f"{prone_ok}/{len(states['prone'])}", flush=True)

    # 2. roll-over random search (first 6 supine/side falls)
    rng = np.random.default_rng(0)
    lo, hi = env.jnt_low, env.jnt_high
    best: tuple[float, np.ndarray, np.ndarray, int] = (-9.0, HOME_Q, HOME_Q, 0)
    for it in range(250):
        if it < 150:
            k1, k2 = rng.uniform(lo, hi), rng.uniform(lo, hi)
        else:
            k1 = np.clip(best[1] + rng.normal(0, 0.3, 15), lo, hi)
            k2 = np.clip(best[2] + rng.normal(0, 0.3, 15), lo, hi)
        k1[14] = k2[14] = 0.0
        tot, n_prone = 0.0, 0
        for st in states["supine"][:6]:
            load(st)
            play(env, roll_sequence(k1, k2), smooth=False)
            g = env.gravity_body()
            tot += g[0]
            n_prone += int(g[0] > 0.7)
        if tot / 6 > best[0]:
            best = (tot / 6, k1, k2, n_prone)
            print("roll", it, n_prone, round(tot / 6, 3), flush=True)
    out = {
        "fall_seeds": "0-29",
        "falls": {k: len(v) for k, v in states.items()},
        "prone": {
            "best": {"hip": hip, "knee": knee, "ankle_offset": off, "neck": neck},
            "grid_success_first5": grid[0][0],
            "success_all_prone": [prone_ok, len(states["prone"])],
        },
        "roll": {
            "score_mean_gravity_x": round(best[0], 4),
            "rolled_to_prone_first6": best[3],
            "k1": np.round(best[1], 3).tolist(),
            "k2": np.round(best[2], 3).tolist(),
        },
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/getup_tuning.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
