"""Live MuJoCo viewer for the Microduck policy.

macOS:  .venv/bin/mjpython scripts/view.py [--policy models/robust] [--script] [--terrain rough]
Linux:  python scripts/view.py ...

Keys (viewer window focused):
  Up / Down     forward speed +/- 0.05 m/s       Left / Right  turn rate +/- 0.2 rad/s
  , / .         sideways speed +/- 0.05 m/s      Space         stop (zero command)
  L  look around   N  nod   C  curious   Q  quack   I  idle
  P  push the robot (0.5 m/s sideways)            G  run the scripted get-up (when fallen)
--script runs a fixed demo: walk, turn, look around, nod, push.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from duck_robot.env import CMD_HIGH, CMD_LOW, DuckEnv, EnvConfig
from duck_robot.getup import run_getup
from duck_robot.policy import Controller, OpenLoop, PPOPolicy

SCRIPT = [  # (start time s, command, show)
    (0.0, (0.0, 0.0, 0.0), "idle"),
    (1.5, (0.15, 0.0, 0.0), "idle"),
    (5.0, (0.15, 0.0, 0.0), "look_around"),
    (9.0, (0.05, 0.0, 0.6), "nod"),
    (12.0, (0.0, 0.08, 0.0), "quack"),
    (15.0, (0.0, 0.0, 0.0), "curious"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="models/robust", help="policy dir or 'open_loop'")
    ap.add_argument("--terrain", default="flat", choices=["flat", "rough", "step"])
    ap.add_argument("--script", action="store_true")
    args = ap.parse_args()

    ctrl: Controller = OpenLoop() if args.policy == "open_loop" else PPOPolicy.from_dir(args.policy)
    env = DuckEnv(
        EnvConfig(
            terrain=args.terrain,
            randomize=False,
            pushes=False,
            max_steps=10**9,
            rough_max_height=0.02,
            step_height=0.015,
            random_yaw=False,
        )
    )
    obs, _ = env.reset(seed=0)
    state = {"cmd": np.zeros(3), "show": "idle", "push": False, "getup": False}
    env.set_command(state["cmd"], "idle")

    def on_key(key: int) -> None:
        c = state["cmd"]
        if key == 265:
            c[0] += 0.05
        elif key == 264:
            c[0] -= 0.05
        elif key == 263:
            c[2] += 0.2
        elif key == 262:
            c[2] -= 0.2
        elif key == ord(","):
            c[1] += 0.05
        elif key == ord("."):
            c[1] -= 0.05
        elif key == ord(" "):
            c[:] = 0.0
        elif key == ord("P"):
            state["push"] = True
        elif key == ord("G"):
            state["getup"] = True
        else:
            shows = {"L": "look_around", "N": "nod", "C": "curious", "Q": "quack", "I": "idle"}
            if 0 <= key < 256 and chr(key) in shows:
                state["show"] = shows[chr(key)]
        state["cmd"] = np.clip(c, CMD_LOW, CMD_HIGH)
        print(f"cmd={np.round(state['cmd'], 2)} show={state['show']}")

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance = 0.9
        while viewer.is_running():
            t0 = time.time()
            if args.script:  # demo loop on simulated time: 22 s, push at 18 s
                k = env.steps % 1100
                t = k * 0.02
                for start, cmd, show in SCRIPT:
                    if t >= start:
                        state["cmd"], state["show"] = np.array(cmd), show
                if k == 900:
                    state["push"] = True
            env.set_command(state["cmd"], state["show"])
            if state["push"]:
                env.push(np.array([0.0, 0.5]))
                state["push"] = False
            if state["getup"] or env.fallen:
                state["getup"] = False
                run_getup(env)
                env.fallen = False
            obs, _, _, _, _ = env.step(ctrl.act(obs))
            viewer.cam.lookat[:] = env.data.qpos[:3]
            viewer.sync()
            if env.steps % 250 == 0:
                print(
                    f"t={env.t:5.1f}s pos={np.round(env.data.qpos[:2], 2)} "
                    f"cmd={np.round(env.cmd, 2)} show={env.show_name}",
                    flush=True,
                )
            time.sleep(max(0.0, 0.02 - (time.time() - t0)))


if __name__ == "__main__":
    main()
