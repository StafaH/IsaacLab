# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Compare frozen full-course results, treating each layout as one independent unit.

Use --audit for eight layouts per family or --replication for 24 fresh layouts per family.
The paired bootstrap describes variation
across layouts for the supplied policies.
Repeated starts do not replace independent training seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from score_approach import paired_delta


def score(path: Path, first: int, size: int):
    """Read one balanced report with a single terminal log interval."""
    data = json.loads(path.read_text())
    args = data["args"]
    if not (args["frozen"] and args["first_episode"] and args["ladder"] == "0,4" and len(data["history"]) == 1):
        raise ValueError(f"{path} requires one frozen log interval covering first episodes on ladder 0,4")
    if args["deadline"] != "total" or args["segment"] != 12 or args["levels"] != "0.8":
        raise ValueError(f"{path} requires level 0.8 and 12 seconds per leg with a total deadline")
    expected, remainder = divmod(args["eval_envs"], 2 * len(data["tasks"]))
    if remainder or not expected:
        raise ValueError(f"Unbalanced evaluation in {path}")
    row = data["history"][0]
    tasks = [f"climb_{i} z0.8 course" for i in range(first, first + size)]
    rates = []
    for task in tasks:
        i = data["tasks"].index(task)
        counts = row["eval/episodes"][i]
        if data["seen"][i] or counts != [expected, 0, 0, 0, expected]:
            raise ValueError(f"{path} requires balanced held-out counts for {task}, got {counts}")
        rates.append([row["eval/tasks"][i][rung] for rung in (0, 4)])
    rates = np.array(rates)
    hits = np.rint(rates * expected).astype(int)
    stable = ""
    if "eval/stable_finishes" in row:
        counts = np.asarray(row["eval/stable_finishes"])[[data["tasks"].index(task) for task in tasks]][:, [0, 4]]
        if (counts < 0).any() or (counts > hits).any():
            raise ValueError(f"Inconsistent one-second finishes in {path}")
        stable = f", held for the final second {int(counts.sum())}/{2 * expected * size}"
    print(
        f"{path.stem} {hits.sum()}/{2 * expected * size} ({rates.mean():.1%}),"
        f" nominal {rates[:, 0].mean():.1%}, perturbed {rates[:, 1].mean():.1%},"
        f" layouts with a finish {(hits.sum(axis=1) > 0).sum()}/{size},"
        f" counts by layout {hits.sum(axis=1).tolist()}{stable}"
    )
    return data["tasks"], data["seen"], args, rates


def score_drops(path: Path):
    """Compare identical one-box layouts at two heights, separating ascent from descent."""
    data = json.loads(path.read_text())
    args = data["args"]
    if not (args["frozen"] and args["first_episode"] and args["ladder"] == "0,1" and len(data["history"]) == 1):
        raise ValueError(f"{path} requires frozen first episodes from the floor and box")
    if args["deadline"] != "total" or args["segment"] != 12 or args["levels"] != "0.8":
        raise ValueError(f"{path} requires level 0.8 and 12 seconds per leg with a total deadline")
    row = data["history"][0]
    expected, remainder = divmod(args["eval_envs"], 2 * len(data["tasks"]))
    if remainder or not expected:
        raise ValueError(f"Unbalanced evaluation in {path}")
    for first, height in ((8500, 45), (8600, 58)):
        results = []
        failures = []
        stable = []
        milestones = []
        for number in range(first, first + 24):
            i = data["tasks"].index(f"climb_{number} z0.8 course")
            if data["seen"][i] or row["eval/episodes"][i] != [expected, expected, 0, 0, 0]:
                raise ValueError(f"Incomplete or trained layout {number} in {path}")
            ends = np.asarray(data["ends"][i], dtype=int)
            floor, top = np.rint(np.array(row["eval/tasks"][i][:2]) * expected).astype(int)
            # Only the floor starters can fail before the box. Success requires holding through the deadline.
            ascended = expected - ends[0, 1:].sum()
            if ends.sum() != 2 * expected or ends[:, 0].sum() != floor + top or not 0 <= floor <= ascended:
                raise ValueError(f"Inconsistent leg totals on layout {number} in {path}")
            if "eval/stable_finishes" in row:
                counts = np.asarray(row["eval/stable_finishes"][i][:2])
                if (counts < 0).any() or (counts > [floor, top]).any():
                    raise ValueError(f"Inconsistent one-second finishes on layout {number} in {path}")
                stable.append(counts)
            if "eval/drop_milestones" in row:
                passed = np.asarray(row["eval/drop_milestones"][i][:2], dtype=int)
                if (
                    (passed < 0).any()
                    or (passed[:, 1] > passed[:, 0]).any()
                    or (passed[:, 0] > [ascended, expected]).any()
                ):
                    raise ValueError(f"Inconsistent descent milestones on layout {number} in {path}")
                milestones.append(passed)
            if "failure_terms" in data:
                # Rung zero climbed here, rung one started here. Segment one is the descent in both cases.
                flags = np.asarray(data["failure_terms"][i], dtype=int)[:2, 1]
                if (flags < 0).any() or (flags > np.array([[ascended - floor], [expected - top]])).any():
                    raise ValueError(f"Inconsistent descent failure counts on layout {number} in {path}")
                failures.append(flags)
            results.append((ascended, floor, top))
        ascended, floor, top = np.sum(results, axis=0)
        total = expected * len(results)
        print(
            f"{path.stem} {height} cm: reached top {ascended}/{total}, finished from floor {floor}/{total},"
            f" finished after arrival {floor}/{ascended}, finished from standing on top {top}/{total}"
        )
        if milestones:
            for name, (edge, supported), starts in zip(
                ("after climb", "standing"), np.sum(milestones, axis=0), (ascended, total)
            ):
                print(f"  {name}, ankle past edge {edge}/{starts}, lower support before end {supported}/{starts}")
        if stable:
            held_floor, held_top = np.sum(stable, axis=0).astype(int)
            print(
                f"  held for the final second after arrival {held_floor}/{ascended}, from standing {held_top}/{total}"
            )
        if failures:
            for name, counts, starts in zip(("after climb", "standing"), np.sum(failures, axis=0), (ascended, total)):
                flags = " ".join(f"{key}={n}" for key, n in zip(data["terms"], counts) if n)
                print(f"  {name}, {starts} attempts, failure flags (can overlap) {flags or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--audit", action="store_true")
    split.add_argument("--replication", action="store_true")
    split.add_argument("--confirmation", action="store_true", help="Use the second set of 48 layouts")
    split.add_argument("--unified", action="store_true", help="Use the new one-stage confirmation split")
    split.add_argument("--dev", action="store_true", help="Use the one-stage development split")
    split.add_argument("--mixed", action="store_true", help="Use continuous crossings followed by a tower")
    split.add_argument("--drops", action="store_true", help="Matched single-box heights and starts")
    options = parser.parse_args()
    if options.drops:
        for report in options.reports:
            score_drops(report)
        raise SystemExit(0)
    start, count = (560, 8) if options.audit else (460, 4)
    tower_start = start + 10
    if options.replication:
        start, tower_start, count = 4000, 4100, 24
    if options.confirmation:
        start, tower_start, count = 5000, 5100, 24
    if options.unified:
        start, tower_start, count = 8000, 8100, 24
    if options.dev:
        start, tower_start, count = 6400, 6500, 4
    families = (("Lines", start), ("Towers", tower_start))
    if options.mixed:
        families, count = (("Mixed", 8200),), 24
    for family, number in families:
        print(family)
        reference = score(options.reports[0], number, count)
        for report in options.reports[1:]:
            result = score(report, number, count)
            paired_delta(reference, result)
