"""Env throughput (control steps/s, single process) at 2 ms vs 4 ms physics timestep.

Writes results/sim_speed.json. Numbers depend on machine load.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from duck_robot.env import DuckEnv, EnvConfig


def main() -> None:
    out = {}
    for dt in (0.002, 0.004):
        env = DuckEnv(EnvConfig(pushes=False))
        env.model.opt.timestep = dt
        env.n_sub = int(round(0.02 / dt))
        env.reset(seed=0)
        n, t0 = 0, time.perf_counter()
        while n < 1000:
            _, _, term, trunc, _ = env.step(np.zeros(14))
            n += 1
            if term or trunc:
                env.reset(seed=n)
        out[f"{dt * 1000:.0f}ms"] = round(n / (time.perf_counter() - t0))
    print(out)
    Path("results/sim_speed.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
