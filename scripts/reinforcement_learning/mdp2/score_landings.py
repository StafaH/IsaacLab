# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Compare fixed and varied landing commands on matched G1 policies and layouts.

Pass the two training directories and a probe directory containing fixed/ and varied/.
For each policy save REPLICATION=drops reports as METHOD_sSEED.d90.json (unmodified),
.d52.json (DROP_DISTANCE=0.52) and .d11.json (DROP_DISTANCE=0.11).
Pass --near to include .mixed_near.json reports on the same layouts at 52 cm.
Pass --confirmation for only the reserved courses, including .mixed_near_test.json with --near.
"""

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
from score_courses import score_drops
from score_study import collect, crossed_interval

METHODS = ["deficit", "deficit_practice", "deficit_goal"]


def contrasts(before: np.ndarray, after: np.ndarray):
    """Preserve the paired seeds and footprints in every difference, including interactions."""
    if before.shape != after.shape or before.ndim != 3 or before.shape[0] != len(METHODS):
        raise ValueError("Expected three matched methods by seed and layout")
    delta = after - before
    yield "mean change", delta.mean(axis=0)
    for i, method in enumerate(METHODS):
        yield f"{method} change", delta[i]
        if i:
            yield f"varied deficit minus {method}", after[0] - after[i]
            yield f"interaction vs {method}", delta[0] - delta[i]


def read_probes(folder: Path, training: Path, seeds: list[int], settings: dict):
    """Keep both starts and all distances for each policy. Validate the loaded checkpoint paths."""
    cells = []
    for method in METHODS:
        for seed in seeds:
            tag = f"{method}_s{seed}"
            distances = []
            for cm in (90, 52, 11):
                path = folder / f"{tag}.d{cm}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    config, rates = score_drops(path)
                if Path(config.pop("load")).resolve() != (training / f"{tag}.pt").resolve():
                    raise ValueError(f"Incorrect training checkpoint for {path}")
                if config.pop("drop_distance", None) != (None if cm == 90 else cm / 100):
                    raise ValueError(f"Incorrect target distance for {path}")
                if config["deadline"] != "total" or not config["drop_audit"] or not config["solid_boxes"]:
                    raise ValueError(f"Expected original total-clock drop tests on solid boxes in {path}")
                if (config["unsafe_limit"], config["impact_limit"], config["contact_grace"]) != (300, 1500, 10):
                    raise ValueError(f"Inconsistent contact limits in {path}")
                config.pop("out")
                config.pop("course_trace", None)
                if config.get("vary_landings") or config.get("finish_clock") or config["eval_envs"] != 3136:
                    raise ValueError(f"Unexpected evaluation condition in {path}")
                if settings.setdefault("drops", config) != config:
                    raise ValueError(f"Drop test settings differ for {path}")
                distances.append(rates)
            cells.append(np.stack(distances))
    return np.stack(cells).reshape(len(METHODS), len(seeds), 3, 2, 24, 3)


def report(label, before, after):
    print(label)
    for method, a, b in zip(METHODS, before, after, strict=True):
        print(f"  {method} fixed {a.mean():.1%}, varied {b.mean():.1%}")
    for name, difference in contrasts(before, after):
        lower, upper = crossed_interval(100 * difference)
        seeds = " ".join(f"{value:+.1f}" for value in 100 * difference.mean(axis=1))
        print(f"  {name} {100 * difference.mean():+.1f} (95% interval {lower:+.1f} to {upper:+.1f}) by seed {seeds}")


def compare(fixed: Path, varied: Path, probes: Path, seeds: list[int], *, confirmation: bool, near: bool):
    original, base = collect(fixed, METHODS, seeds, confirmation, near=near)
    changed, new = collect(varied, METHODS, seeds, confirmation, near=near)
    for settings, enabled in ((original, False), (changed, True)):
        config, _ = settings["training"]
        if config.pop("vary_landings", False) != enabled or config.pop("finish_clock", False):
            raise ValueError("Expected matched segment clocks with different training landing targets")
        if config["deadline"] != "segment" or not config["solid_boxes"]:
            raise ValueError("Expected segment training on solid terrain")
    if original != changed:
        raise ValueError("Unmatched training or evaluation conditions")
    print(f"Seeds {seeds}. Differences in percentage points with crossed seed and layout resampling.")
    if not confirmation:
        settings = {}
        a = read_probes(probes / "fixed", fixed, seeds, settings)
        b = read_probes(probes / "varied", varied, seeds, settings)
        for d, cm in ((1, 52), (0, 90), (2, 11)):
            for h, height in ((1, 58), (0, 45)):
                for j, start in ((2, "top"), (1, "floor")):
                    label = f"{height} cm drop with target {cm} cm beyond the edge, {start} start"
                    report(label, a[:, :, d, h, :, j], b[:, :, d, h, :, j])
    for name in base:
        report(name, base[name][..., 0], new[name][..., 0])
    if near:
        report(
            "Change from 90 to 52 cm on identical combined courses",
            base["combined_near"][..., 0] - base["combined"][..., 0],
            new["combined_near"][..., 0] - new["combined"][..., 0],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("varied", type=Path)
    parser.add_argument("probes", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--near", action="store_true")
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    compare(args.fixed, args.varied, args.probes, args.seeds, confirmation=args.confirmation, near=args.near)
