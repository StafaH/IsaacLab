# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Score balanced first episodes, treating each approach as one unit."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def score(path: Path):
    data = json.loads(path.read_text())
    args = data["args"]
    row = data["history"][-1]
    if not (args["first_episode"] and args["frozen"] and args["ladder"] == "0,4"):
        raise ValueError(f"{path} requires frozen first episodes on ladder 0,4")
    expected = args["eval_envs"] // (2 * len(data["tasks"]))
    groups = {"train": [], "held": []}
    for name, seen, counts, rates in zip(
        data["tasks"], data["seen"], row["eval/episodes"], row["eval/tasks"], strict=True
    ):
        if counts != [expected, 0, 0, 0, expected]:
            raise ValueError(f"{path} incomplete evaluation for {name}: {counts}")
        if name.endswith(" course") and not name.startswith("climb_238 "):
            groups["train" if seen else "held"].append((rates[0], rates[4]))
    if [len(group) for group in groups.values()] not in ([32, 8], [0, 40]):
        raise ValueError(f"{path} requires the validation or audit split")
    for split, group in groups.items():
        if not group:
            continue
        nominal, perturbed = zip(*group, strict=True)
        print(
            f"{path.stem} {split} nominal {mean(nominal):.1%} perturbed {mean(perturbed):.1%}"
            f" worst perturbed {min(perturbed):.1%}"
        )

    return data["tasks"], data["seen"], args, np.array(groups["held"])


def paired_delta(reference, candidate):
    """Resample paired approaches, keeping the nominal and perturbed scores together."""
    tasks, seen, args, base = reference
    other_tasks, other_seen, other_args, rates = candidate
    if tasks != other_tasks or seen != other_seen:
        raise ValueError("Paired evaluations require identical tasks and splits")
    for key in (
        "seed",
        "num_envs",
        "eval_envs",
        "segment",
        "deadline",
        "offset",
        "turn",
        "radius",
        "unsafe_limit",
        "impact_limit",
    ):
        if args[key] != other_args[key]:
            raise ValueError(f"Mismatched setting {key}")
    change = rates - base
    indices = np.random.default_rng(7).integers(len(change), size=(10000, len(change)))
    intervals = np.quantile(change[indices].mean(axis=1), [0.025, 0.975], axis=0)
    for i, label in enumerate(("nominal", "perturbed")):
        print(
            f"{label} paired change {100 * change[:, i].mean():+.1f} pp"
            f" (95% bootstrap interval {100 * intervals[0, i]:+.1f} to {100 * intervals[1, i]:+.1f})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--paired", action="store_true", help="Compare each subsequent report to the first")
    options = parser.parse_args()
    reference = score(options.reports[0])
    for report in options.reports[1:]:
        result = score(report)
        if options.paired:
            paired_delta(reference, result)
