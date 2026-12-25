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


def check_frequency(report: dict, path: Path, fine: bool):
    """Keep 240 Hz diagnostics separate. Only older standard reports can lack timing metadata."""
    if fine or "physics_dt" in report or "step_dt" in report:
        physics_dt = 1 / (240 if fine else 120)
        if not np.isclose(report.get("physics_dt", 0), physics_dt) or not np.isclose(report.get("step_dt", 0), 1 / 30):
            raise ValueError(f"Unexpected physics or control frequency in {path}")


def mixed_losses(ends: np.ndarray, hits: np.ndarray, starts: int):
    """Count first failures and exposures on three crossings followed by a variable-length tower.

    Each unsuccessful attempt contributes to exactly one loss. The risk set for each leg
    excludes all prior losses. Pool tower climbs and turns so every layout has the same bins.
    """
    if ends.ndim != 3 or ends.shape[1] < 7 or ends.shape[2] != 3 or (ends < 0).any():
        raise ValueError("Expected nonnegative completion, timeout and early-exit counts per segment")
    if (ends.sum((1, 2)) != starts).any() or (ends[:, :6, 0] > 0).any() or (ends[:, :, 0].sum(1) != hits).any():
        raise ValueError("Inconsistent combined course outcomes")
    lost = ends[:, :, 1:].sum(2)
    losses = np.column_stack((lost[:, :6], lost[:, 6:].sum(1)))
    exposed = starts - np.cumsum(losses, axis=1) + losses
    return losses, exposed


def describe_mixed(data, indices, hits, starts):
    """Distinguish errors reaching a box from errors on the way down and on the tower."""
    ends = np.asarray(data["ends"], dtype=int)[indices]
    losses, exposed = mixed_losses(ends, hits, starts)
    labels = ["up 1", "down 1", "up 2", "down 2", "up 3", "down 3", "tower"]
    print("  losses / attempts entering each leg")
    print("   ", ", ".join(f"{k} {n}/{s}" for k, n, s in zip(labels, losses.sum(0), exposed.sum(0))))
    if "failure_terms" in data:
        flags = np.asarray(data["failure_terms"], dtype=int)[indices].sum((0, 1))
        for label, group in (("ascents", slice(0, 6, 2)), ("descents", slice(1, 6, 2)), ("tower", slice(6, None))):
            counts = flags[group].sum(0)
            if (counts < 0).any() or (counts > losses[:, group].sum()).any():
                raise ValueError(f"Invalid failure counts for {label}")
            terms = " ".join(f"{key}={n}" for key, n in zip(data["terms"], counts, strict=True) if n)
            print(f"  {label}, failure flags (can overlap) {terms or 'none'}")
        if data["args"].get("contact_regions"):
            row = data["history"][0]
            after_hold = np.asarray(row["eval/after_hold_terms"], dtype=int)[indices].sum((0, 1))
            early, late = contact_regions(data["terms"], flags, after_hold)
            if after_hold[:6].any() or (after_hold.sum(0) > np.asarray(row["eval/lost_finish"])[indices].sum()).any():
                raise ValueError("Invalid contact events after a final hold")
            for label, group in (("before a one-second hold", early), ("after a one-second hold", late)):
                print(f"  tower {label}, unsafe contacts by region (can overlap) {group}")


def contact_regions(terms: list[str], flags: np.ndarray, after_hold: np.ndarray):
    """Separate terminal contacts during the tower from losses following a sustained goal arrival."""
    if flags.shape != after_hold.shape or (after_hold < 0).any() or (after_hold > flags).any():
        raise ValueError("Invalid contact counts after a hold")
    names = ["unsafe_trunk", "unsafe_hip", "unsafe_knee", "unsafe_shoulder"]
    regions = [terms.index(name) for name in names]
    results = []
    for subset in (flags - after_hold, after_hold):
        total = subset[:, terms.index("unsafe_contact")]
        parts = subset[:, regions]
        if (parts.max(1) > total).any() or (parts.sum(1) < total).any():
            raise ValueError("Regional flags disagree with unsafe contacts")
        results.append(dict(zip(names, parts[6:].sum(0).tolist(), strict=True)))
    return results


def finish_speeds(row, indices, counts):
    """Pool only episodes that held the final goal throughout the motion measurement."""
    values = np.asarray(row["eval/held_speed_sum"])[indices][:, [0, 4]]
    if values.shape != (*counts.shape, 2) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected nonnegative root and ankle speed sums for both starts")
    if values[counts == 0].any():
        raise ValueError("Speed without a held finish")
    if not counts.sum():
        return ""
    root, ankles = values.sum((0, 1)) / counts.sum()
    return f", mean speed during held finishes (m/s) root {root:.3f}, ankles {ankles:.3f}"


def score(path: Path, first: int, size: int, *, fine=False):
    """Read one balanced report with a single terminal log interval."""
    data = json.loads(path.read_text())
    check_frequency(data, path, fine)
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
        if "eval/settled" in row:
            indices = [data["tasks"].index(t) for t in tasks]
            settled = np.asarray(row["eval/settled"])[indices][:, [0, 4]]
            lost = np.asarray(row["eval/lost_finish"])[indices][:, [0, 4]]
            retained = settled - lost
            if (
                (lost < 0).any()
                or (lost > expected - hits).any()
                or (retained < counts).any()
                or (retained > hits).any()
            ):
                raise ValueError(f"Inconsistent earlier holds in {path}")
            stable += f", held at any time {int(settled.sum())}, then failed {int(lost.sum())}"
            # Older logs can contain a cached speed from the opening control steps.
            if row.get("eval/held_speed_source") == "com_projection":
                stable += finish_speeds(row, indices, counts)
    print(
        f"{path.stem} {hits.sum()}/{2 * expected * size} ({rates.mean():.1%}),"
        f" nominal {rates[:, 0].mean():.1%}, perturbed {rates[:, 1].mean():.1%},"
        f" layouts with a finish {(hits.sum(axis=1) > 0).sum()}/{size},"
        f" counts by layout {hits.sum(axis=1).tolist()}{stable}"
    )
    if first in (8200, 8300, 8700, 8800, 9400, 9600, 9700, 30200, 30300, 32200) and "ends" in data:
        describe_mixed(data, [data["tasks"].index(t) for t in tasks], hits.sum(1), 2 * expected)
    return data["tasks"], data["seen"], args, rates


def score_drops(path: Path, *, confirmation=False, fine=False):
    """Compare identical one-box layouts at two heights, separating ascent from descent."""
    data = json.loads(path.read_text())
    check_frequency(data, path, fine)
    args = data["args"]
    if not (args["frozen"] and args["first_episode"] and args["ladder"] == "0,1" and len(data["history"]) == 1):
        raise ValueError(f"{path} requires frozen first episodes from the floor and box")
    deadline = "segment" if args.get("drop_probe") else "total"
    if confirmation and (deadline != "total" or args.get("seed") != 212):
        raise ValueError(f"Expected the reserved drop seed and total deadline in {path}")
    if args["deadline"] != deadline or args["segment"] != 12 or args["levels"] != "0.8":
        raise ValueError(f"{path} requires level 0.8 and 12 seconds per leg with a {deadline} deadline")
    row = data["history"][0]
    expected, remainder = divmod(args["eval_envs"], 2 * len(data["tasks"]))
    if remainder or not expected:
        raise ValueError(f"Unbalanced evaluation in {path}")
    by_height = []
    low, high = (9000, 9100) if confirmation else (8500, 8600)
    for first, height in ((low, 45), (high, 58)):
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
            # Only floor starters can fail before the box. Success requires being at the goal at the deadline.
            ascended = expected - ends[0, 1:].sum()
            if args.get("drop_probe") and row["eval/drop_arrivals"][i] != ascended:
                raise ValueError(f"Mismatched approach and arrival counts for {number} in {path}")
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
        by_height.append(np.asarray(results) / expected)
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
    return args, np.stack(by_height)


def descent_effects(cells):
    """Return the two marginal effects and their interaction for each paired layout and outcome."""
    original, even, forward, both = cells
    return {
        "forward clips": 0.5 * ((forward - original) + (both - even)),
        "uniform resets": 0.5 * ((even - original) + (both - forward)),
        "interaction": (both - forward) - (even - original),
    }


def score_descent_study(paths: list[Path]):
    """Pair a single training seed across the four combinations of clips and tracking resets."""
    cells = {}
    settings = None
    for path in paths:
        if not path.name.endswith(".drops.json"):
            raise ValueError(f"Expected a .drops.json report, got {path}")
        training = json.loads(path.with_name(path.name.removesuffix(".drops.json") + ".json").read_text())
        config = training["args"].copy()
        audit, results = score_drops(path)
        if audit.get("drop_probe") or audit.get("drop_distance") is not None:
            raise ValueError("The clip study requires the original drop targets, actions and deadlines")
        if not config["save"] or Path(config.pop("save")).name != Path(audit.pop("load")).name:
            raise ValueError(f"Unmatched training and evaluation checkpoints in {path}")
        if training["history"][-1]["iteration"] != config["iterations"]:
            raise ValueError(f"Incomplete training in {path}")
        if any(config.get(key) for key in ("load", "teacher", "teacher_log", "distill", "replay_allocation")):
            raise ValueError(f"Expected a from-scratch policy in {path}")
        cell = (config.pop("down_clips"), config.pop("uniform_down_starts"))
        if cell in cells:
            raise ValueError(f"Repeated descent condition {cell}")
        cells[cell] = results
        config.pop("out")
        audit.pop("out")
        audit.pop("course_trace", None)
        if settings is not None and settings != (config, audit):
            raise ValueError(f"Unmatched training or evaluation settings in {path}")
        settings = config, audit
    keys = [(clips, reset) for clips in ("0,5", "15,24") for reset in (False, True)]
    if set(cells) != set(keys):
        raise ValueError("Expected original and forward clips, each with adaptive and uniform resets")
    report_drop_changes(descent_effects([cells[key] for key in keys]))


def score_arrival_pair(paths: list[Path]):
    """Compare action memory interventions for the same frozen policy and matched descent clock.

    Only floor starters are exposed to the intervention. Standing starts and events before
    reaching the box measure differences that can arise even without a change of command.
    """
    cells = {}
    settings = None
    for path in paths:
        config, rates = score_drops(path)
        probe = config.pop("drop_probe", None)
        config.pop("out", None)
        if probe not in ("matched", "clear") or probe in cells:
            raise ValueError("Expected one matched and one clear probe")
        if not config.get("load") or (settings is not None and settings != config):
            raise ValueError(f"Unmatched policy or evaluation settings in {path}")
        settings = config
        cells[probe] = rates
    if len(cells) != 2:
        raise ValueError("Expected one matched and one clear probe")
    change = cells["clear"] - cells["matched"]
    report_drop_changes({"cleared minus retained action memory": change})
    return change


def report_drop_changes(effects: dict[str, np.ndarray]):
    """Resample the same footprints for each height and report changes per attempted start."""
    indices = np.random.default_rng(7).integers(24, size=(10000, 24))
    print("Paired changes in percentage points. Intervals resample layouts for this seed only.")
    # Arrival itself depends on the policy. Compare floor starts unconditionally and isolate
    # descent with the separately randomized standing starts, keeping the two heights paired.
    for effect, change in effects.items():
        for label, rates in zip(("45 cm", "58 cm", "pooled"), (*change, change.mean(0))):
            lower, upper = np.quantile(100 * rates[indices].mean(1), [0.025, 0.975], axis=0)
            for i, name in enumerate(("reached top", "finished from floor", "finished from top")):
                print(
                    f"  {effect}, {label}, {name} {100 * rates[:, i].mean():+.1f}"
                    f" (95% interval {lower[i]:+.1f} to {upper[i]:+.1f})"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--audit", action="store_true")
    split.add_argument(
        "--paired_routes", action="store_true", help="Reserved paired-practice courses and landing goals"
    )
    split.add_argument("--replication", action="store_true")
    split.add_argument("--ledge_test", action="store_true", help="Independent lines, towers and mixed ledge courses")
    split.add_argument("--confirmation", action="store_true", help="Use the second set of 48 layouts")
    split.add_argument("--unified", action="store_true", help="Use the new one-stage confirmation split")
    split.add_argument("--walk_test", action="store_true", help="Walking allocation follow-up on lines and towers")
    split.add_argument("--walk_mixed_test", action="store_true", help="Walking allocation follow-up on mixed routes")
    split.add_argument("--identity", action="store_true", help="Tracking assignment on mixed routes")
    split.add_argument("--identity_near", action="store_true", help="Tracking assignment with closer targets")
    split.add_argument("--dev", action="store_true", help="Use the one-stage development split")
    split.add_argument("--mixed", action="store_true", help="Use continuous crossings followed by a tower")
    split.add_argument("--mixed_test", action="store_true", help="Reserved combined courses for confirmation")
    split.add_argument("--mixed_near", action="store_true", help="Combined courses with 52 cm landing commands")
    split.add_argument("--mixed_near_test", action="store_true", help="Reserved combined courses with 52 cm landings")
    split.add_argument("--drops", action="store_true", help="Matched single-box heights and starts")
    split.add_argument("--drops_test", action="store_true", help="Reserved single-box heights and starts")
    split.add_argument(
        "--arrival_pair", action="store_true", help="Matched descent clock with and without action memory"
    )
    split.add_argument("--descent_study", action="store_true", help="Four paired drop reports with training logs")
    parser.add_argument("--fine_physics", action="store_true", help="Require the 240 Hz development diagnostic")
    options = parser.parse_args()
    if options.fine_physics and not (options.mixed or options.drops):
        parser.error("Use --fine_physics only on development mixed courses and drops")
    if options.arrival_pair:
        score_arrival_pair(options.reports)
        raise SystemExit(0)
    if options.descent_study:
        score_descent_study(options.reports)
        raise SystemExit(0)
    if options.drops or options.drops_test:
        for report in options.reports:
            score_drops(report, confirmation=options.drops_test, fine=options.fine_physics)
        raise SystemExit(0)
    start, count = (560, 8) if options.audit else (460, 4)
    tower_start = start + 10
    if options.replication:
        start, tower_start, count = 4000, 4100, 24
    if options.confirmation:
        start, tower_start, count = 5000, 5100, 24
    if options.unified:
        start, tower_start, count = 8000, 8100, 24
    if options.walk_test:
        start, tower_start, count = 9200, 9300, 24
    if options.dev:
        start, tower_start, count = 6400, 6500, 4
    families = (("Lines", start), ("Towers", tower_start))
    if options.paired_routes:
        count = 24
        families = (("Lines", 30000), ("Towers", 30100), ("Mixed", 30200), ("Mixed with nearer targets", 30300))
    if options.ledge_test:
        count = 24
        families = (("Lines", 32000), ("Towers", 32100), ("Mixed", 32200))
    if options.mixed:
        families, count = (("Mixed", 8200),), 24
    if options.mixed_test:
        families, count = (("Mixed", 8700),), 24
    if options.walk_mixed_test:
        families, count = (("Mixed", 9400),), 24
    if options.identity or options.identity_near:
        families, count = (("Mixed", 9700 if options.identity_near else 9600),), 24
    if options.mixed_near or options.mixed_near_test:
        families, count = (("Mixed with nearer targets", 8800 if options.mixed_near_test else 8300),), 24
    for family, number in families:
        print(family)
        reference = score(options.reports[0], number, count, fine=options.fine_physics)
        for report in options.reports[1:]:
            result = score(report, number, count, fine=options.fine_physics)
            paired_delta(reference, result)
