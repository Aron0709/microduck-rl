"""Why kp = 3.0: hold the HOME pose open-loop for 4 s with different servo gains.

Writes results/kp_stand_test.json (trunk height and tilt after 4 s, nominal physics).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from duck_robot.env import DuckEnv, EnvConfig
from duck_robot.model import HOME_Q


def main() -> None:
    out = {}
    for kp in (0.55, 1.0, 2.0, 3.0, 4.0):
        env = DuckEnv(EnvConfig(randomize=False, pushes=False, obs_noise=False, random_yaw=False))
        env.nominal_servo.kp[:] = kp
        env.reset(seed=0)
        for _ in range(200):
            env.simulate(HOME_Q)
        tilt = float(np.degrees(np.arccos(np.clip(-env.gravity_body()[2], -1, 1))))
        out[str(kp)] = {
            "trunk_height_m": round(float(env.data.qpos[2]), 4),
            "tilt_deg": round(tilt, 1),
        }
        print(kp, out[str(kp)])
    Path("results").mkdir(exist_ok=True)
    Path("results/kp_stand_test.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
