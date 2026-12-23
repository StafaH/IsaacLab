# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure curriculum timing and opportunities to practice descents in a training log.

Use the training motion directory, robot USD and one or more training JSON files. This
analysis only uses training starts. The policy may lose tracking before a landing or
land earlier or later than the reference. Reset counts cannot establish safe contact.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from parkour_clips import Descent, measure_descent


def curriculum(run: dict) -> dict:
    """Report updates by family, retaining missing milestones as right-censored observations."""
    config, history = run["args"], run["history"]
    final = len(config["course_offsets"].split(",")) - 1
    updates = np.array([row["iteration"] for row in history])
    levels = np.array([row["terrain_levels"] for row in history])
    progress = np.array([row["full/progress"] for row in history])
    counts = np.array([row["full/episodes"] for row in history])
    if (
        final < 1
        or config["log_interval"] != config["interval"]
        or not np.all(np.diff(updates, prepend=0) == config["interval"])
    ):
        raise ValueError("Expected one log row per curriculum interval starting on flat routes")
    if levels[0].any() or (levels > final).any() or not np.isin(np.diff(levels, axis=0), (0, 1)).all():
        raise ValueError("Invalid curriculum levels")

    def first(mask):
        return [int(updates[hit.argmax()]) if hit.any() else None for hit in mask.T]

    # A row records the level during the block, before any promotions from that block.
    # Full height means permission to start the hardest routes, even if some earlier
    # episodes are still in flight. It says nothing about completing those routes.
    return {
        "updates_observed": int(updates[-1]),
        "training_steps_per_update": config["steps"] * config["num_envs"],
        "flat_half_coverage": first((levels == 0) & (counts > 0) & (progress >= 0.5)),
        "first_block_at_full_height": first(levels == final),
    }


def descent_starts(history: list[dict], task: str, motion: Descent, grace: int) -> dict:
    """Count resets by source frame for a tracking task starting at the top of the box."""
    counts = np.array([row["down_tracking_starts"][task] for row in history])
    if counts.shape != (len(history), motion.goal - motion.begin) or (counts < 0).any():
        raise ValueError(f"Unexpected tracking reset histogram for {task}")
    if not motion.begin <= motion.landing <= motion.goal or grace < 0:
        raise ValueError(f"Invalid landing or contact grace for {task}")
    starts = np.arange(motion.begin, motion.goal)
    lead = motion.landing - starts
    totals = counts.sum(axis=0)
    return {
        "drop_m": float(motion.drop),
        "total": int(totals.sum()),
        "during_stand": int(totals[starts < motion.stop].sum()),
        "before_landing": int(totals[lead > 0].sum()),
        "lead_exceeds_grace": int(totals[lead > grace].sum()),
    }


def practice(run: dict, motions: Path, robot) -> dict:
    """Reconstruct descent windows from the same raw poses and foot spheres used by the robot."""
    config = run["args"]
    if config["frozen"] or config["down_start"] != "top" or config["contact_grace"] < 0:
        raise ValueError("Expected training from top standing frames with nonnegative contact grace")
    result = curriculum(run)
    result["contact_grace"] = grace = config["contact_grace"]
    result["descents"] = {}
    for name, seen in zip(run["tasks"], run["seen"], strict=True):
        clip, level, kind = name.split()
        if seen and kind == "down":
            motion = measure_descent(robot, motions / f"{clip}_{level}.json")
            if motion is None:
                raise ValueError(f"Cannot locate a first landing in {name}")
            result["descents"][name] = descent_starts(run["history"], name, motion, grace)
    return result


if __name__ == "__main__":
    from pxr import Usd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    robot = Usd.Stage.Open(str(args.robot))
    reports = {str(path): practice(json.loads(path.read_text()), args.motions, robot) for path in args.logs}
    print(json.dumps(reports, indent=2))
