"""Print the README result tables (Markdown) straight from results/edge_cases.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def pct(s: dict[str, Any]) -> str:
    return f"{s['falls']}/{s['episodes']} ({100 * s['fall_rate']:.0f} %)"


def f3(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def main() -> None:
    res = json.loads(Path("results/edge_cases.json").read_text())
    names = [k for k in res if not k.startswith("_")]
    meta = res.get("_meta", {})
    print(f"_{meta.get('episodes')} episodes per cell, seeds {meta.get('seed')}+i_\n")

    if all("push" in res[n] for n in names):
        levels = list(res[names[0]]["push"].keys())
        print("**(a) Pushes** - falls while walking at 0.1 m/s, one push after 2 s, 3 s to recover")
        print("(nominal physics; half lateral, half forward/backward)\n")
        hdr = " | ".join(
            f"Δv {lv} m/s ({res[names[0]]['push'][lv]['impulse_Ns']} N·s)" for lv in levels
        )
        print(f"| policy | {hdr} |")
        print("|---" * (len(levels) + 1) + "|")
        for n in names:
            print(f"| {n} | " + " | ".join(pct(res[n]["push"][lv]) for lv in levels) + " |")
        print()
    if all("push_dr" in res[n] for n in names):
        print("**Push 0.4 m/s, random direction, randomized physics/servos**\n")
        print("| policy | falls |\n|---|---|")
        for n in names:
            print(f"| {n} | {pct(res[n]['push_dr'])} |")
        print()
    if all("rough" in res[n] for n in names):
        levels = list(res[names[0]]["rough"].keys())
        print(
            "**(b) Uneven floor** - 10 s of random velocity + head commands on a random heightfield\n"
        )
        print(
            "| policy | "
            + " | ".join(f"{float(h) * 100:.0f} cm bumps: falls / vel. err" for h in levels)
            + " |"
        )
        print("|---" * (len(levels) + 1) + "|")
        for n in names:
            cells = [
                f"{pct(res[n]['rough'][h])} / {f3(res[n]['rough'][h]['mean_v_err'])}"
                for h in levels
            ]
            print(f"| {n} | " + " | ".join(cells) + " |")
        print()
    if all("step" in res[n] for n in names):
        levels = list(res[names[0]]["step"].keys())
        print(
            "**(b) Step** - walk at 0.15 m/s onto a step 0.25 m ahead; crossed = no fall and x > 0.65 m\n"
        )
        print(
            "| policy | "
            + " | ".join(f"{float(h) * 100:.1f} cm: crossed / falls" for h in levels)
            + " |"
        )
        print("|---" * (len(levels) + 1) + "|")
        for n in names:
            cells = [
                f"{res[n]['step'][h]['crossed']}/{res[n]['step'][h]['episodes']} / {res[n]['step'][h]['falls']}"
                for h in levels
            ]
            print(f"| {n} | " + " | ".join(cells) + " |")
        print()
    for key, title in (("tracking", "nominal physics"), ("tracking_dr", "randomized physics")):
        if all(key in res[n] for n in names):
            print(f"**Command tracking, flat floor, {title}** - 10 s episodes, random commands\n")
            print(
                "| policy | falls | mean ‖v_xy − cmd‖ (m/s) | mean abs(ω_z − cmd) (rad/s) | head joint RMS err (rad) |"
            )
            print("|---|---|---|---|---|")
            for n in names:
                s = res[n][key]
                print(
                    f"| {n} | {pct(s)} | {f3(s['mean_v_err'])} | {f3(s['mean_w_err'])} | {f3(s['mean_h_err'])} |"
                )
            print()
    for n in names:
        if "getup" in res[n]:
            g = res[n]["getup"]
            print(
                f"**(c) Get-up** (walking policy afterwards: {n}): pushed over in "
                f"{g['fell_after_push']}/{g['episodes']} episodes; scripted get-up succeeded in "
                f"{g['getup_success']}/{g['fell_after_push']} (prone {g['prone_falls_success'][1]}/"
                f"{g['prone_falls_success'][0]}, supine/side {g['supine_falls_success'][1]}/"
                f"{g['supine_falls_success'][0]}); then walked 3 s without falling in "
                f"{g['getup_then_walk_3s']}/{g['getup_success']}.\n"
            )


if __name__ == "__main__":
    main()
