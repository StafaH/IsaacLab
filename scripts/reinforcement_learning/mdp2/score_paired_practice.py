# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Audit from-scratch clip allocation and its out-of-interval predictions.

Pass one or more training JSONs for the same protocol. Partial training logs are
accepted and marked incomplete. Rates are fractions. A lagged effect describes
the next simulator intervention on the same motion, not the causal effect of
changing the training budget. Compare frozen policies to measure the latter.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from score_study import verify_clip_failures


def check_weights(rule, observed, previous):
    """Reconstruct the selection probabilities from ranks in the preceding interval."""
    if rule == "deficit":
        return  # Complete histories for this control are checked by verify_clip_failures.
    if previous is None or rule == "uniform":
        expected = np.full_like(observed, 1 / len(observed))
    else:
        # If two uniform draws compete, a tie group wins when both draws are at or
        # below it and at least one is in the group. Divide its mass equally.
        _, group, counts = np.unique(previous, return_inverse=True, return_counts=True)
        cdf = counts.cumsum() / len(observed)
        expected = (np.diff(np.r_[0.0, cdf**2]) / counts)[group]
    if rule in ("shuffled", "shuffled_gap"):
        expected, observed = np.sort(expected), np.sort(observed)
    if not np.allclose(observed, expected, rtol=0, atol=1.0e-6):
        raise ValueError("Tracking probabilities do not implement the preceding clip priorities")


def check_support_gap(support, tasks, observed):
    """Reconstruct the allocation signal from completed pre-reach episodes in each tracking role."""
    expected = np.zeros(len(tasks))
    ids = support["tasks"]
    if len(set(ids)) != len(ids) or not set(ids).issubset(tasks):
        raise ValueError("Invalid support source tasks")
    for i, task in enumerate(ids):
        rates = []
        for role in ("student", "tracker"):
            counts = support[role][i]
            attempts, transfers = counts[0], counts[-1]
            if not 0 <= transfers <= min(counts[2], counts[4]) <= attempts:
                raise ValueError("Invalid support transfer count")
            if attempts:
                rates.append(transfers / attempts)
        if len(rates) == 2:
            expected[tasks.index(task)] = np.sign(rates[1] - rates[0])
    if not np.array_equal(expected, observed):
        raise ValueError("Priority does not match the hand-to-foot transfer gap")


def summarize_practice(run):
    """Verify role budgets, intervention totals and scheduling delay on each logged interval."""
    args = run["args"]
    rule = args["practice_rule"]
    if rule not in ("verified", "shuffled", "uniform", "deficit", "support_gap", "shuffled_gap"):
        raise ValueError("Expected paired practice")
    if any(args.get(key) for key in ("load", "teacher", "distill", "replay_allocation", "frozen", "probe_dynamics")):
        raise ValueError("Only from-scratch training is eligible")
    interval = args["interval"]
    if interval != args["log_interval"] or interval % 25 or args["ladder"] != "0,1,2,3,4":
        raise ValueError("Expected a complete ladder with aligned trial intervals")
    held = ~np.asarray(run["seen"], dtype=bool)
    clips = ~held & np.asarray([not name.endswith(" course") for name in run["tasks"]])
    slots = args["eval_envs"] - 5 * len(held)
    if slots <= 0 or slots % 6 or not clips.any():
        raise ValueError("Incomplete paired simulator budget")
    if rule == "deficit":
        verify_clip_failures(run, held)
    previous = None
    groups = {label: np.zeros((2, 7)) for label in ("all", "preferred", "neutral", "rejected")}
    active = 0
    total = 0
    for i, row in enumerate(run["history"], 1):
        data = row["practice"]
        if row["iteration"] != i * interval or data["blocks"] != interval // 25 - int(i == 1):
            raise ValueError("Missing or misaligned trial blocks")
        if data["tasks"] != np.flatnonzero(clips).tolist():
            raise ValueError("Trial sources do not match the training clips")
        weights = np.asarray(row["task_shares"])
        counts = np.asarray(row["transitions_by_task"])
        expected = interval * args["steps"] * args["num_envs"]
        if (
            weights[:, held].any()
            or counts[:, held].any()
            or weights[1, ~clips].any()
            or counts[1, ~clips].any()
            or counts.sum() != expected
            or counts[1].sum() != expected * args["share"]
            or not np.allclose(weights.sum(axis=1), 1.0)
        ):
            raise ValueError("Incorrect training role or task budget")
        check_weights(rule, weights[1, clips], previous)
        trials = np.asarray(data["trials"])
        totals = np.asarray(data["totals"])
        if (
            trials.shape != (clips.sum(), 2)
            or totals.shape != (clips.sum(), 2, 6)
            or not np.array_equal(trials[:, 0], trials[:, 1])
            or trials.min() < 0
            or trials[:, 0].sum() > data["blocks"] * slots // 6
            or np.any(np.abs(totals) > trials[..., None])
            or not np.allclose(totals[..., 5] - totals[..., 4], totals[..., 0])
            or not np.isfinite(data["model"]).all()
        ):
            raise ValueError("Inconsistent paired trial results")
        evidence = np.concatenate((trials[..., None], totals), axis=2)
        groups["all"] += evidence.sum(0)
        if previous is not None:
            for label, selected in (
                ("preferred", previous > 0),
                ("neutral", previous == 0),
                ("rejected", previous < 0),
            ):
                groups[label] += evidence[selected].sum(0)
            active += int(np.ptp(previous) > 0)
        previous = np.asarray(data["priority"])
        if rule in ("support_gap", "shuffled_gap"):
            check_support_gap(row["tracking_support"], data["tasks"], previous)
        if previous.shape != (clips.sum(),) or not np.isin(previous, [-1, 0, 0.5, 1]).all():
            raise ValueError("Invalid trial priority")
        total += expected

    def rate(row):
        n, success, rank, shared, disagreement, nominal, changed = row
        result = {"trials": int(n), "shared_successes": int(shared)}
        if n:
            result.update(effect=success / n, original=nominal / n, update=changed / n, disagreement=disagreement / n)
        if shared:
            result["motion_rank"] = rank / shared
        return result

    return {
        "rule": rule,
        "seed": args["seed"],
        "complete": total == args["iterations"] * args["steps"] * args["num_envs"],
        "training_transitions": total,
        "paired_transitions": total // args["num_envs"] * slots,
        "nonuniform_decisions": active,
        "intervals": len(run["history"]),
        "outcomes": {label: {"stop": rate(value[0]), "continue": rate(value[1])} for label, value in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    table = {}
    shared = None
    for path in args.reports:
        report = json.loads(path.read_text())
        config = {k: v for k, v in report["args"].items() if k not in ("seed", "out", "save", "practice_rule")}
        if shared is not None and config != shared:
            raise ValueError(f"Methods use different training settings in {path}")
        shared = config
        table[str(path)] = summarize_practice(report)
    print(json.dumps(table, indent=2, allow_nan=False))
