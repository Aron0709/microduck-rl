"""Edge-case evaluation with fixed seeds: pushes, uneven floor, a step, command tracking.

Every episode uses seed ``base_seed + i`` for i in range(n), so all controllers face exactly the
same randomized physics, terrains, commands and push directions.

    python -m duck_robot.evaluate --policies open_loop runs/nominal runs/robust --episodes 50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from duck_robot.env import DuckEnv, EnvConfig
from duck_robot.model import N_POLICY
from duck_robot.policy import Controller, OpenLoop, PPOPolicy

PUSH_LEVELS = (0.0, 0.2, 0.4, 0.6, 0.8)  # m/s velocity change of the trunk
ROUGH_LEVELS = (0.01, 0.02, 0.03)  # m peak-to-peak heightfield amplitude
STEP_LEVELS = (0.01, 0.015, 0.02)  # m step height


def load_controller(spec: str) -> Controller:
    if spec == "open_loop":
        return OpenLoop()
    p = Path(spec)
    return PPOPolicy.from_dir(p, "final", p.name)


def _rollout(
    env: DuckEnv,
    ctrl: Controller,
    seed: int,
    steps: int,
    push_at: int = -1,
    dv: np.ndarray | None = None,
) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed)
    v_err, w_err, h_err = [], [], []
    fell = False
    for i in range(steps):
        if i == push_at and dv is not None:
            env.push(env.yaw_rot()[:2, :2] @ dv)
        obs, _, term, _, info = env.step(ctrl.act(obs))
        if i >= 25:  # ignore the first 0.5 s (start-up transient)
            v_err.append(float(np.linalg.norm(info["v_local"] - info["cmd"][:2])))
            w_err.append(abs(info["wz"] - info["cmd"][2]))
            h_err.append(info["head_err"])
        if term:
            fell = True
            break
    return {
        "fell": fell,
        "steps": i + 1,
        "x": float(env.data.qpos[0]),
        "v_err": float(np.mean(v_err)) if v_err else float("nan"),
        "w_err": float(np.mean(w_err)) if w_err else float("nan"),
        "h_err": float(np.mean(h_err)) if h_err else float("nan"),
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    falls = sum(r["fell"] for r in rows)
    out: dict[str, Any] = {
        "episodes": len(rows),
        "falls": falls,
        "fall_rate": falls / len(rows),
    }
    for k in ("v_err", "w_err", "h_err"):
        vals = [r[k] for r in rows if not np.isnan(r[k])]
        out[f"mean_{k}"] = float(np.mean(vals)) if vals else None
    return out


def eval_push(ctrl: Controller, n: int, seed: int) -> dict[str, Any]:
    """Walk at 0.1 m/s on flat ground (nominal physics), one push after 2 s, 3 s to recover.

    Push direction alternates: even episodes lateral (+-y), odd episodes sagittal (+-x).
    """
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
    res: dict[str, Any] = {}
    for lvl in PUSH_LEVELS:
        rows = []
        for i in range(n):
            rng = np.random.default_rng(seed + i)
            sign = 1.0 if rng.uniform() < 0.5 else -1.0
            dv = np.array([0.0, sign * lvl]) if i % 2 == 0 else np.array([sign * lvl, 0.0])
            rows.append(_rollout(env, ctrl, seed + i, 250, push_at=100, dv=dv))
        s = _summary(rows)
        s["impulse_Ns"] = round(lvl * env.total_mass, 3)
        s["falls_lateral"] = sum(r["fell"] for j, r in enumerate(rows) if j % 2 == 0)
        s["falls_sagittal"] = sum(r["fell"] for j, r in enumerate(rows) if j % 2 == 1)
        res[f"{lvl:.1f}"] = s
    return res


def eval_push_dr(ctrl: Controller, n: int, seed: int, lvl: float = 0.4) -> dict[str, Any]:
    """Same push test but with randomized physics/servos (unseen by the nominal policy)."""
    env = DuckEnv(
        EnvConfig(
            randomize=True,
            pushes=False,
            fixed_command=(0.1, 0.0, 0.0),
            fixed_show="idle",
            random_yaw=False,
        )
    )
    rows = []
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        ang = rng.uniform(-np.pi, np.pi)
        rows.append(
            _rollout(env, ctrl, seed + i, 250, 100, lvl * np.array([np.cos(ang), np.sin(ang)]))
        )
    return _summary(rows)


def eval_tracking(ctrl: Controller, n: int, seed: int, randomize: bool) -> dict[str, Any]:
    """10 s episodes of random velocity + head commands on flat ground, no pushes."""
    env = DuckEnv(EnvConfig(randomize=randomize, pushes=False, obs_noise=True, max_steps=500))
    return _summary([_rollout(env, ctrl, seed + i, 500) for i in range(n)])


def eval_rough(ctrl: Controller, n: int, seed: int) -> dict[str, Any]:
    res = {}
    for h in ROUGH_LEVELS:
        env = DuckEnv(
            EnvConfig(
                terrain="rough", randomize=False, pushes=False, rough_max_height=h, max_steps=500
            )
        )
        res[f"{h:.3f}"] = _summary([_rollout(env, ctrl, seed + i, 500) for i in range(n)])
    return res


def eval_step(ctrl: Controller, n: int, seed: int) -> dict[str, Any]:
    """Walk forward at 0.15 m/s towards a step 0.25 m ahead; success = no fall and x > 0.65 m."""
    res = {}
    for h in STEP_LEVELS:
        env = DuckEnv(
            EnvConfig(
                terrain="step",
                randomize=False,
                pushes=False,
                step_height=h,
                fixed_command=(0.15, 0.0, 0.0),
                fixed_show="idle",
                max_steps=500,
            )
        )
        rows = [_rollout(env, ctrl, seed + i, 500) for i in range(n)]
        s = _summary(rows)
        s["crossed"] = sum((not r["fell"]) and r["x"] > 0.65 for r in rows)
        s["mean_x"] = float(np.mean([r["x"] for r in rows]))
        res[f"{h:.3f}"] = s
    return res


def eval_getup(ctrl: Controller, n: int, seed: int) -> dict[str, Any]:
    """Knock the robot over (hard push), run the scripted get-up, then hand over to ``ctrl``
    and walk for 3 s. Success = upright after the get-up AND no fall during the 3 s walk."""
    from duck_robot.getup import make_fall, run_getup

    env = DuckEnv(
        EnvConfig(
            randomize=False,
            pushes=False,
            fixed_command=(0.1, 0.0, 0.0),
            fixed_show="idle",
            random_yaw=False,
        )
    )
    fallen = upright = walked = 0
    by_side = {"prone": [0, 0], "supine": [0, 0]}
    for i in range(n):
        if not make_fall(env, seed + i):
            continue
        fallen += 1
        side = "prone" if env.gravity_body()[0] > 0 else "supine"
        by_side[side][0] += 1
        if not run_getup(env):
            continue
        upright += 1
        by_side[side][1] += 1
        env.prev_action = np.zeros(N_POLICY)
        obs = env._obs()
        ok = True
        for _ in range(150):
            obs, _, term, _, _ = env.step(ctrl.act(obs))
            if term:
                ok = False
                break
        walked += ok
    return {
        "episodes": n,
        "fell_after_push": fallen,
        "getup_success": upright,
        "getup_then_walk_3s": walked,
        "prone_falls_success": by_side["prone"],
        "supine_falls_success": by_side["supine"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["open_loop", "models/robust"])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument(
        "--tests",
        nargs="+",
        default=["push", "push_dr", "tracking", "tracking_dr", "rough", "step"],
    )
    ap.add_argument("--out", default="results/edge_cases.json")
    args = ap.parse_args()
    out_path = Path(args.out)
    results: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {}
    tests = {
        "push": eval_push,
        "push_dr": eval_push_dr,
        "tracking": lambda c, n, s: eval_tracking(c, n, s, False),
        "tracking_dr": lambda c, n, s: eval_tracking(c, n, s, True),
        "rough": eval_rough,
        "step": eval_step,
        "getup": eval_getup,
    }
    for spec in args.policies:
        ctrl = load_controller(spec)
        entry = results.setdefault(ctrl.name, {})
        for t in args.tests:
            t0 = time.time()
            entry[t] = tests[t](ctrl, args.episodes, args.seed)
            print(
                f"{ctrl.name:10s} {t:12s} {time.time() - t0:6.1f}s {json.dumps(entry[t])[:300]}",
                flush=True,
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            results["_meta"] = {"episodes": args.episodes, "seed": args.seed}
            out_path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
