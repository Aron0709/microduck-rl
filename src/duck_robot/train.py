"""Train a PPO policy (stable-baselines3) for the Microduck.

Example (robust policy, the one used in the README):
    OMP_NUM_THREADS=2 python -m duck_robot.train --name robust --minutes 70
Baseline without domain randomization / pushes / rough ground:
    OMP_NUM_THREADS=2 python -m duck_robot.train --name nominal --no-dr --minutes 30
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from duck_robot.env import DuckEnv, EnvConfig


def make_config(
    robust: bool,
    max_push: float = 0.35,
    rough_max: float = 0.02,
    push_interval: tuple[float, float] = (2.0, 4.0),
    step_prob: float = 0.0,
    step_max: float = 0.02,
    foot_clearance: float = 0.0,
    foot_drag: float = 0.0,
) -> EnvConfig:
    if robust:
        return EnvConfig(
            terrain="rough",
            randomize=True,
            pushes=True,
            obs_noise=True,
            max_push=max_push,
            rough_max_height=rough_max,
            push_interval=push_interval,
            step_prob=step_prob,
            step_max=step_max,
            foot_clearance=foot_clearance,
            foot_drag=foot_drag,
        )
    return EnvConfig(terrain="flat", randomize=False, pushes=False, obs_noise=False)


def _make_env(
    robust: bool,
    rank: int,
    seed: int,
    max_push: float,
    rough_max: float,
    push_interval: tuple[float, float],
    step_prob: float = 0.0,
    step_max: float = 0.02,
    foot_clearance: float = 0.0,
    foot_drag: float = 0.0,
):  # type: ignore[no-untyped-def]
    def _init() -> Monitor:
        cfg = make_config(
            robust,
            max_push,
            rough_max,
            push_interval,
            step_prob,
            step_max,
            foot_clearance,
            foot_drag,
        )
        env = DuckEnv(cfg)
        env.reset(seed=seed + 1000 * rank)
        return Monitor(env)

    return _init


class TimeBudget(BaseCallback):
    """Stop after ``minutes`` of wall-clock time and checkpoint every ``every`` steps."""

    def __init__(self, minutes: float, out: Path, every: int):
        super().__init__()
        self.deadline = time.time() + 60.0 * minutes
        self.out = out
        self.every = every
        self.next_ckpt = every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_ckpt:
            self.next_ckpt += self.every
            self._save(f"ckpt_{self.num_timesteps // 1000}k")
        return time.time() < self.deadline

    def _save(self, tag: str) -> None:
        assert self.model is not None
        self.model.save(self.out / f"{tag}.zip")
        venv = self.model.get_vec_normalize_env()
        if venv is not None:
            venv.save(str(self.out / f"{tag}_vecnorm.pkl"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="robust")
    ap.add_argument("--no-dr", action="store_true", help="nominal physics, no pushes, flat")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--steps", type=int, default=50_000_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-push", type=float, default=0.35, help="m/s, training push size")
    ap.add_argument("--rough-max", type=float, default=0.02, help="m, max heightfield amplitude")
    ap.add_argument("--push-interval", type=float, nargs=2, default=[2.0, 4.0])
    ap.add_argument(
        "--step-prob", type=float, default=0.0, help="fraction of episodes with a sharp step"
    )
    ap.add_argument("--step-max", type=float, default=0.02, help="m, max training step height")
    ap.add_argument(
        "--foot-clearance",
        type=float,
        default=0.0,
        help="weight of the swing-foot clearance reward",
    )
    ap.add_argument(
        "--foot-drag", type=float, default=0.0, help="weight of the stance-foot drag penalty"
    )
    ap.add_argument("--resume", default=None, help="run dir to continue (final.zip + vecnorm)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    robust = not args.no_dr
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    fns = [
        _make_env(
            robust,
            i,
            args.seed,
            args.max_push,
            args.rough_max,
            tuple(args.push_interval),
            args.step_prob,
            args.step_max,
            args.foot_clearance,
            args.foot_drag,
        )
        for i in range(args.envs)
    ]
    raw: VecEnv = SubprocVecEnv(fns) if args.envs > 1 else DummyVecEnv(fns)
    if args.resume:
        venv = VecNormalize.load(str(Path(args.resume) / "final_vecnorm.pkl"), raw)
        model = PPO.load(str(Path(args.resume) / "final.zip"), env=venv, device="cpu")
    else:
        venv = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy",
            venv,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=1024,
            n_epochs=5,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            max_grad_norm=1.0,
            policy_kwargs=dict(
                net_arch=dict(pi=[128, 128], vf=[128, 128]),
                activation_fn=torch.nn.ELU,
                log_std_init=-1.0,
            ),
            seed=args.seed,
            verbose=0,
            device="cpu",
        )
    model.set_logger(configure(str(out), ["csv"]))
    meta = {
        "name": args.name,
        "robust": robust,
        "envs": args.envs,
        "seed": args.seed,
        "resumed_from": args.resume,
        "max_push": args.max_push,
        "rough_max": args.rough_max,
        "push_interval": args.push_interval,
        "step_prob": args.step_prob,
        "step_max": args.step_max,
        "foot_clearance": args.foot_clearance,
        "foot_drag": args.foot_drag,
        "start_timesteps": int(model.num_timesteps),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    cb = TimeBudget(args.minutes, out, every=1_000_000)
    cb.next_ckpt = (model.num_timesteps // cb.every + 1) * cb.every
    t0 = time.time()
    model.learn(
        total_timesteps=args.steps,
        callback=cb,
        progress_bar=False,
        reset_num_timesteps=args.resume is None,
    )
    cb._save("final")
    meta["timesteps"] = int(model.num_timesteps)
    meta["wall_clock_min"] = round((time.time() - t0) / 60.0, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
    venv.close()


if __name__ == "__main__":
    main()
