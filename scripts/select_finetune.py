"""Pick between candidate policies on a *validation* seed set (disjoint from the test seeds).

Score = total falls over the push test (all levels) + the uneven-floor test, 25 episodes each,
seeds 20000+i (the README tables use seeds 10000+i). Writes results/finetune_selection.json.

    python scripts/select_finetune.py runs/robust3 runs/ftA runs/ftB
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from duck_robot.evaluate import eval_push, eval_rough
from duck_robot.policy import PPOPolicy


def main() -> None:
    out = {}
    for d in sys.argv[1:]:
        pol = PPOPolicy.from_dir(d)
        push = eval_push(pol, 25, 20_000)
        rough = eval_rough(pol, 25, 20_000)
        falls = sum(v["falls"] for v in push.values()) + sum(v["falls"] for v in rough.values())
        out[Path(d).name] = {
            "push_falls": {k: v["falls"] for k, v in push.items()},
            "rough_falls": {k: v["falls"] for k, v in rough.items()},
            "total_falls": falls,
        }
        print(Path(d).name, out[Path(d).name], flush=True)
    best = min(out, key=lambda k: out[k]["total_falls"])
    Path("results/finetune_selection.json").write_text(
        json.dumps(
            {"seeds": "20000+i", "episodes": 25, "candidates": out, "selected": best}, indent=2
        )
    )
    print("selected", best)


if __name__ == "__main__":
    main()
