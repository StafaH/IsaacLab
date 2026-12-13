# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Score balanced first episodes, treating each approach as one unit."""

import argparse
import json
from pathlib import Path
from statistics import mean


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
    if [len(group) for group in groups.values()] != [32, 8]:
        raise ValueError(f"{path} requires 32 training and eight held-out approaches")
    for split, group in groups.items():
        nominal, perturbed = zip(*group, strict=True)
        print(
            f"{path.stem} {split} nominal {mean(nominal):.1%} perturbed {mean(perturbed):.1%}"
            f" worst perturbed {min(perturbed):.1%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    for report in parser.parse_args().reports:
        score(report)
