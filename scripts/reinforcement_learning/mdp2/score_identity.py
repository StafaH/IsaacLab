# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test tracking assignment while retaining adaptive goal practice on varied landing targets.

Use SOLID_BOXES=1 HEIGHT_STUDY=1 WALK_REFERENCES=1 VARY_LANDINGS=1 with unified_parkour.sh.
Add deficit_tracking_shuffled to the braking study at seeds 222, 223 and 224. Freeze all
nine policies before generating the paired routes. Prepare and evaluate with audit_courses.sh
using REPLICATION=identity and identity_near. Save METHOD_sSEED.REPLICATION.json next to
each corresponding final checkpoint, then run score_identity.py ROOT/scratch.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from score_study import crossed_interval, read_family, training_settings

METHODS = ("deficit", "deficit_tracking_shuffled", "deficit_practice")
SEEDS = (222, 223, 224)


def verify_goal_practice(run: dict, motions: Path):
    """Recover the unpermuted goal weights from prior trials and the two logged terrain levels."""
    args = run["args"]
    if args["gate"] or args["interval"] != args["log_interval"] or args["course_credit"] != "waypoints":
        raise ValueError("Expected waypoint credit and ungated allocation logged at each update of the sampler")
    offsets = [int(x) for x in args["course_offsets"].split(",")]
    routes = np.array([int(x) for x in args["full_courses"].split(",")]).reshape(2, -1)
    course = np.array([name.endswith(" course") for name in run["tasks"]])
    indices = {int(name.split("_")[1].split()[0]): i for i, name in enumerate(run["tasks"]) if course[i]}
    levels = np.array([[[indices[int(n) + offset] for n in family] for offset in offsets] for family in routes])
    seen = np.asarray(run["seen"], dtype=bool)
    # The displaced trial starts at the first waypoint. Course credit is the fraction
    # of remaining legs completed from the start, including the final goal if successful.
    legs = []
    for name in np.array(run["tasks"])[course]:
        clip, level, _ = name.split()
        metadata = json.loads((motions / f"{clip}_{level}.json").read_text())
        legs.append(metadata["course"]["waypoints"] - 1)
    remaining = np.maximum(np.asarray(legs)[:, None] - [0, 1, 2, 3, 0], 1)
    success = np.zeros((len(seen), 5))
    for row in run["history"]:
        active = seen & ~course
        for stages, level in zip(levels, row["terrain_levels"], strict=True):
            active[stages[: level + 2]] = True
        failures = 1 - success
        goal = np.where(course, (failures[:, :4].mean(1) + failures[:, 4]) / 2, failures[:, 4])
        priority = active * (goal + 0.05 * max(goal[active].max(), 0.001))
        weights = np.asarray(row["task_shares"][0])
        if weights[~seen].any() or not np.allclose(weights, priority / priority.sum(), atol=1e-6, rtol=0):
            raise ValueError(f"Incorrect adaptive goal weights at update {row['iteration']}")
        completed = np.asarray(row["eval/episodes"]) > 0
        rates = np.asarray(row["eval/tasks"], dtype=float)
        rates[course] = np.asarray(row["eval/waypoints"])[course] / remaining
        success[completed] += args["smooth"] * (rates[completed] - success[completed])


def collect_identity(folder: Path):
    """Check training and evaluation parity and return method × seed × distance × layout × metric."""
    conditions = {}
    records = []
    for method in METHODS:
        for seed in SEEDS:
            tag = f"{method}_s{seed}"
            train = folder / f"{tag}.json"
            config, trained = training_settings(train, seed)
            verify_goal_practice(json.loads(train.read_text()), folder / "motions")
            if not config.get("vary_landings") or config.get("finish_clock") or config["deadline"] != "segment":
                raise ValueError(f"Expected varied distances and the original segment clock in {train}")
            budget = (config["num_envs"], config["steps"], config["iterations"], config["eval_envs"])
            if budget != (4096, 10, 12000, 1360) or not config["solid_boxes"]:
                raise ValueError(f"Incorrect training budget or collision geometry in {train}")
            if conditions.setdefault("train", (config, trained)) != (config, trained):
                raise ValueError(f"Unmatched training conditions for {tag}")
            for split, first in (("identity", 9600), ("identity_near", 9700)):
                path = folder / f"{tag}.{split}.json"
                numbers = range(first, first + 24)
                scores, audit = read_family(path, f"{tag}.pt", trained, numbers, with_holds=True)
                report = json.loads(path.read_text())
                if Path(report["args"]["load"]).resolve() != (folder / f"{tag}.pt").resolve():
                    raise ValueError(f"Wrong policy in {path}")
                if audit["seed"] != 215 or audit["eval_envs"] != 1600 or not audit["solid_boxes"]:
                    raise ValueError(f"Incorrect evaluation conditions in {path}")
                expected = ",".join(map(str, numbers))
                if audit.pop("courses") != expected or audit.pop("holdout_clips") != expected:
                    raise ValueError(f"Incorrect layout assignment in {path}")
                if conditions.setdefault("audit", audit) != audit:
                    raise ValueError(f"Evaluation settings differ for {path}")
                ids = [report["tasks"].index(f"climb_{n} z0.8 course") for n in numbers]
                terms = [report["terms"].index(term) for term in ("unsafe_contact", "foot_impact")]
                flags = np.asarray(report["failure_terms"])[ids].sum((1, 2))[:, terms] / 64
                if (flags < 0).any() or (flags > 1 - scores[:, :1]).any():
                    raise ValueError(f"Contact flags exceed losses for {tag}")
                records.append(np.column_stack((scores, flags)))
    return np.stack(records).reshape(len(METHODS), len(SEEDS), 2, 24, 8)


def report_identity(results: np.ndarray):
    """Keep both versions of a layout paired when estimating changes in the assignment effect."""
    print(f"Seeds {SEEDS}. Percentages use every start. Contact flags may overlap.")
    for label, column in (("Completion", 0), ("Late loss", 5), ("Restricted contact", 6), ("Foot impact", 7)):
        values = results[..., column]
        for k, cm in enumerate((90, 52)):
            print(f"{label} at {cm} cm")
            for method, rates in zip(METHODS, values[:, :, k], strict=True):
                seeds = " ".join(f"{v:.1%}" for v in rates.mean(1))
                print(f"  {method} {rates.mean():.1%} by seed {seeds}")
        for a, b in ((0, 1), (0, 2), (1, 2)):
            changes = 100 * (values[a] - values[b])
            print(f"  {METHODS[a]} minus {METHODS[b]}, percentage points")
            for name, diff in (
                ("90", changes[:, 0]),
                ("52", changes[:, 1]),
                ("52 minus 90", changes[:, 1] - changes[:, 0]),
            ):
                low, high = crossed_interval(diff)
                seeds = " ".join(f"{v:+.1f}" for v in diff.mean(1))
                print(f"    {name} cm {diff.mean():+.1f} [{low:+.1f}, {high:+.1f}] by seed {seeds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report_identity(collect_identity(parser.parse_args().folder))
