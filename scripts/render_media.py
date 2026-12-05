"""Render the README GIFs offscreen with mujoco.Renderer (MUJOCO_GL=egl on headless Linux).

python scripts/render_media.py --baseline models/nominal --robust models/robust
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from duck_robot.env import DuckEnv, EnvConfig
from duck_robot.getup import make_fall, run_getup
from duck_robot.model import HOME_Q
from duck_robot.policy import Controller, OpenLoop, PPOPolicy

W, H = 360, 270
STRIDE = 3  # render every 3rd control step -> 16.7 fps


def _env(**kw: object) -> DuckEnv:
    cfg = EnvConfig(randomize=False, pushes=False, random_yaw=False, max_steps=10**6, **kw)  # type: ignore[arg-type]
    env = DuckEnv(cfg)
    return env


def _frame(env: DuckEnv, label: str, azimuth: float = 120.0, dist: float = 0.68) -> Image.Image:
    import mujoco

    if env._renderer is None:
        env._renderer = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.12]
    cam.distance = dist
    cam.azimuth = azimuth
    cam.elevation = -12
    env._renderer.update_scene(env.data, cam)
    img = Image.fromarray(env._renderer.render())
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 22], fill=(255, 255, 255))
    draw.text((6, 5), label, fill=(20, 20, 20))
    return img


def _save(frames: list[Image.Image], path: Path, fps: float = 50 / STRIDE) -> None:
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=96) for f in frames]
    pal[0].save(
        path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True
    )
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")


def find_push_scenario(baseline: Controller, robust: Controller) -> dict[str, float]:
    """First (seed, lateral push) of the evaluation-style push test where the baseline falls and
    the robust policy does not. Seeds/levels are scanned in a fixed order (no hand-picking)."""
    from duck_robot.evaluate import _rollout

    env = DuckEnv(
        EnvConfig(
            randomize=False,
            pushes=False,
            obs_noise=True,
            fixed_command=(0.1, 0.0, 0.0),
            fixed_show="idle",
            random_yaw=False,
        )
    )
    tried = 0
    for dv in (0.4, 0.5, 0.6):
        for seed in range(30):
            for sign in (1.0, -1.0):
                tried += 1
                push = np.array([0.0, sign * dv])
                b = _rollout(env, baseline, seed, 250, 100, push)["fell"]
                if not b:
                    continue
                if not _rollout(env, robust, seed, 250, 100, push)["fell"]:
                    return {"seed": seed, "dv_y": float(sign * dv), "scenarios_tried": tried}
    return {"seed": 0, "dv_y": 0.5, "scenarios_tried": tried}


def push_compare(
    baseline: Controller, robust: Controller, out: Path, dv: float = 0.5, seed: int = 1
) -> None:
    cols = []
    for ctrl, title in ((baseline, f"baseline: {baseline.name}"), (robust, f"ours: {robust.name}")):
        env = _env(fixed_command=(0.1, 0.0, 0.0), fixed_show="idle", obs_noise=True)
        obs, _ = env.reset(seed=seed)
        frames, fallen = [], False
        for i in range(250):
            if i == 100:
                env.push(env.yaw_rot()[:2, :2] @ np.array([0.0, dv]))
            label = f"{title} | push {dv} m/s" if 100 <= i < 125 else title
            if fallen:
                env.simulate(HOME_Q)
                label = f"{title} | FELL"
            else:
                obs, _, term, _, _ = env.step(ctrl.act(obs))
                fallen = term
            if i % STRIDE == 0:
                frames.append(_frame(env, label, azimuth=180.0))
        cols.append(frames)
        env.close()
    merged = []
    for a, b in zip(cols[0], cols[1], strict=True):
        im = Image.new("RGB", (2 * W, H))
        im.paste(a, (0, 0))
        im.paste(b, (W, 0))
        merged.append(im)
    _save(merged, out)


def personality(ctrl: Controller, out: Path) -> None:
    env = _env()
    obs, _ = env.reset(seed=2)
    plan = [
        (0, (0.0, 0.0, 0.0), "look_around"),
        (100, (0.15, 0.0, 0.0), "idle"),
        (200, (0.12, 0.0, 0.0), "look_around"),
        (300, (0.05, 0.0, 0.6), "nod"),
        (400, (0.0, 0.0, 0.0), "quack"),
        (475, (0.0, 0.0, 0.0), "curious"),
    ]
    frames = []
    for i in range(550):
        for start, cmd, show in plan:
            if i == start:
                env.set_command(np.array(cmd), show)
        obs, _, term, _, _ = env.step(ctrl.act(obs))
        if i % STRIDE == 0:
            frames.append(
                _frame(
                    env,
                    f"cmd v={env.cmd[0]:.2f} m/s, yaw={env.cmd[2]:.1f} rad/s | {env.show_name}",
                    azimuth=120 + 0.1 * i,
                    dist=0.62,
                )
            )
        if term:
            break
    _save(frames, out)


def getup(ctrl: Controller, out: Path, seed: int) -> None:
    env = _env(fixed_command=(0.1, 0.0, 0.0), fixed_show="idle")
    frames: list[Image.Image] = []
    make_fall(env, seed)  # (not rendered) a hard push knocks it over
    frames += [_frame(env, "fallen") for _ in range(10)]
    # replay the get-up while recording
    orig = env.simulate
    count = [0]

    def rec(target: np.ndarray) -> float:
        r = orig(target)
        count[0] += 1
        if count[0] % STRIDE == 0:
            frames.append(_frame(env, "scripted get-up"))
        return r

    env.simulate = rec  # type: ignore[method-assign]
    ok = run_getup(env)
    env.simulate = orig  # type: ignore[method-assign]
    obs = env._obs()
    env.prev_action = np.zeros(14)
    for i in range(100):
        obs, _, term, _, _ = env.step(ctrl.act(obs))
        if i % STRIDE == 0:
            frames.append(_frame(env, f"get-up {'ok' if ok else 'failed'} -> walking policy"))
        if term:
            break
    _save(frames, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="models/nominal")
    ap.add_argument("--robust", default="models/robust")
    ap.add_argument("--getup-seed", type=int, default=3)
    args = ap.parse_args()
    media = Path("media")
    media.mkdir(exist_ok=True)
    base: Controller = (
        OpenLoop() if args.baseline == "open_loop" else PPOPolicy.from_dir(args.baseline)
    )
    rob = PPOPolicy.from_dir(args.robust)
    sc = find_push_scenario(base, rob)
    print("push scenario", sc)
    Path("results/gif_push_scenario.json").write_text(json.dumps(sc, indent=2))
    push_compare(base, rob, media / "push_compare.gif", dv=sc["dv_y"], seed=int(sc["seed"]))
    personality(rob, media / "personality.gif")
    getup(rob, media / "getup.gif", args.getup_seed)


if __name__ == "__main__":
    main()
