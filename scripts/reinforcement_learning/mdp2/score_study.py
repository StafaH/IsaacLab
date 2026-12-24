# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare matched from-scratch G1 samplers over independent training seeds and shared course layouts.

Pass the training directory, --seeds 201 202 203 and --methods progress transfer uniform deficit.
Use --confirmation for .test.json and .mixed_test.json reports from the reserved layouts.
Use --finish_folder to pair a second set of runs trained through the course deadline.
Use --breakdown to partition combined outcomes by the first failed stage, including late losses.
Differences are relative to the first method. Repeated starts stay together within each layout.

For the separate walking allocation intervention, use the walklib training root from run_parkour_study.py.
With SOLID_BOXES=1, HEIGHT_STUDY=1 and WALK_REFERENCES=1, run unified_parkour.sh ROOT deficit_clips_balanced SEED
for seeds 222, 223 and 224. Freeze all final weights before preparing the two new splits. Run audit_courses.sh
with REPLICATION=walk_test and walk_mixed_test on all four methods, saving METHOD_sSEED.REPLICATION.json
beside each checkpoint. Compare the new courses with

    score_study.py ROOT/scratch --walk_holdout --seeds 222 223 224 \
        --methods deficit_clips deficit_clips_balanced uniform deficit_clips_shuffled
"""

import argparse
import json
from pathlib import Path

import numpy as np
from score_courses import check_frequency, mixed_losses


def crossed_interval(delta: np.ndarray):
    """Resample whole seeds and whole layouts, keeping each layout common to every sampled seed."""
    seeds, layouts = delta.shape
    rng = np.random.default_rng(17)
    seed = rng.integers(seeds, size=(10000, seeds, 1))
    layout = rng.integers(layouts, size=(10000, 1, layouts))
    return np.quantile(delta[seed, layout].mean((1, 2)), [0.025, 0.975])


def check_method(method: str, config: dict):
    """Only allow differences in the sampler or the explicitly named control."""
    rule, _, variant = method.partition("_")
    if rule not in ("uniform", "progress", "deficit", "transfer", "height") or variant not in (
        "",
        "clips",
        "clips_balanced",
        "clips_shuffled",
        "tracking_shuffled",
        "practice",
        "shuffled",
        "static",
        "goal",
        "stop",
        "walk",
    ):
        raise ValueError(f"Unknown condition {method}")
    if variant == "static" and rule != "height":
        raise ValueError(f"Unknown static condition {method}")
    if variant in ("clips_balanced", "tracking_shuffled") and rule != "deficit":
        raise ValueError(f"Unknown tracking allocation condition {method}")
    if rule == "height" and variant not in ("", "shuffled", "static"):
        raise ValueError(f"Unknown height matching condition {method}")
    expected = {
        "allocation": rule,
        "allocation_role": "clips" if variant.startswith("clips") else "practice" if variant == "practice" else "both",
        "preserve_walk_share": variant == "clips_balanced",
        "shuffle_allocation": variant in ("shuffled", "clips_shuffled", "tracking_shuffled"),
        "shuffle_tracking_only": variant == "tracking_shuffled",
        "fixed_walk": variant == "static",
        "share": 0.0 if variant == "goal" else 0.25,
        "quiet_finish": variant == "stop",
        "vary_walk_distance": variant == "walk",
    }
    optional = {"quiet_finish", "vary_walk_distance", "fixed_walk", "preserve_walk_share", "shuffle_tracking_only"}
    for key, value in expected.items():
        if config.get(key, False if key in optional else None) != value:
            raise ValueError(f"Incorrect {key} for {method}")
    return set(expected)


def training_settings(path: Path, seed: int):
    """Reject transfers of trained state, held-out exposure or missing training transitions."""
    run = json.loads(path.read_text())
    config = run["args"]
    if config["seed"] != seed or config["frozen"] or not config["course_offsets"]:
        raise ValueError(f"Expected training seed {seed} with the terrain curriculum in {path}")
    config.setdefault("motion_cost", 0.0)
    config.setdefault("motion_root", False)
    if config.pop("practice_rule", None) or config.pop("route_preview", False) or config.pop("stop_practice", False):
        raise ValueError(f"Paired practice and route preview change the original study protocol in {path}")
    if config.pop("probe_dynamics", None) is not None:
        raise ValueError(f"Expected a training run, got a dynamics audit in {path}")
    if config.pop("exit_actor", None) is not None or config.pop("exit_distance", 0.9) != 0.9:
        raise ValueError(f"Unexpected continuation diagnostic during training in {path}")
    if config.pop("exit_match", "pose") != "pose":
        raise ValueError(f"Unexpected exit window selector during training in {path}")
    if config.pop("drop_probe", None) is not None or config.pop("drop_distance", None) is not None:
        raise ValueError(f"Unexpected drop probe during training in {path}")
    if config.pop("contact_regions", False):
        raise ValueError(f"Unexpected contact diagnostic during training in {path}")
    if any(config.get(key) for key in ("teacher", "teacher_log", "load", "distill", "replay_allocation")):
        raise ValueError(f"Expected a random initial policy in {path}")
    if Path(config["save"]).stem != path.stem or run["history"][-1]["iteration"] != config["iterations"]:
        raise ValueError(f"Expected a final training report in {path}")
    held = ~np.array(run["seen"])
    if config["allocation"] == "height":
        verify_matching(run, held)
    if config["allocation"] == "deficit" and config["share"] and config["allocation_role"] != "practice":
        verify_clip_failures(run, held)
    if config["allocation_role"] == "clips" or config["allocation"] == "uniform":
        verify_uniform_practice(run, held)
    previous = 0
    for row in run["history"]:
        counts = np.asarray(row["transitions_by_task"])
        steps = (row["iteration"] - previous) * config["steps"]
        expected = steps * config["num_envs"]
        tracked = steps * round(config["num_envs"] * config["share"])
        if steps <= 0 or counts[:, held].any() or counts.sum() != expected or counts[1].sum() != tracked:
            raise ValueError(f"Invalid interaction budget or held-out exposure in {path}")
        previous = row["iteration"]
    variable = check_method(path.stem.removesuffix(f"_s{seed}"), config) | {"out", "save", "seed"}
    settings = {key: value for key, value in config.items() if key not in variable}
    return settings, {task for task, seen in zip(run["tasks"], run["seen"], strict=True) if seen}


def verify_uniform_practice(run: dict, held: np.ndarray):
    """Check the size and uniformity of the goal distribution as the two terrain families unlock."""
    config = run["args"]
    stages = len(config["course_offsets"].split(","))
    per_family = len(config["full_courses"].split(",")) // 2
    clips = ~held & np.array([not name.endswith(" course") for name in run["tasks"]])
    for row in run["history"]:
        weights = np.asarray(row["task_shares"])[0]
        # The two families have equal size and permit practice one level ahead.
        expected = clips.sum() + per_family * sum(min(level + 2, stages) for level in row["terrain_levels"])
        active = weights > 0
        if (
            active.sum() != expected
            or weights[held].any()
            or not active[clips].all()
            or not np.allclose(weights[active], 1 / expected, rtol=0, atol=1e-7)
            or weights[~active].any()
        ):
            raise ValueError(f"Incorrect uniform practice probabilities at update {row['iteration']}")


def verify_clip_failures(run: dict, held: np.ndarray):
    """Recover tracking probabilities from completed goal trials starting on the motion."""
    config = run["args"]
    if config["interval"] != config["log_interval"] or config.get("gate"):
        raise ValueError("Expected ungated clip failures logged at every allocation interval")
    clips = ~held & np.array([not name.endswith(" course") for name in run["tasks"]])
    if not clips.any():
        raise ValueError("Expected at least one training clip")
    # Use the four reference starts. The fifth, displaced start informs goal practice.
    success = np.zeros((clips.sum(), 4))
    expected = np.full(clips.sum(), 1 / clips.sum())
    walking = np.array([name.endswith(" walk") for name in run["tasks"]])[clips]
    if config.get("preserve_walk_share") and (not walking.any() or walking.all()):
        raise ValueError("Expected walking and non-walking clips")
    for row in run["history"]:
        weights = np.asarray(row["task_shares"])[1]
        observed = weights[clips]
        if config["shuffle_allocation"]:
            observed, expected = np.sort(observed), np.sort(expected)
        if weights[~clips].any() or not np.allclose(observed, expected, rtol=0, atol=1.0e-6):
            raise ValueError(f"Clip weights disagree with prior goal trials at update {row['iteration']}")
        completed = np.asarray(row["eval/episodes"])[clips, :4] > 0
        rates = np.asarray(row["eval/tasks"])[clips, :4]
        success[completed] += config["smooth"] * (rates[completed] - success[completed])
        failed = 1 - success.mean(axis=1)
        priority = failed + 0.05 * max(failed.max(), 0.001)
        expected = priority / priority.sum()
        if config.get("preserve_walk_share"):
            for group in (walking, ~walking):
                expected[group] *= group.mean() / expected[group].sum()


def verify_matching(run: dict, held: np.ndarray):
    """Reconstruct tracking probabilities independently from the preceding interval of full-course losses."""
    config = run["args"]
    if config["interval"] != config["log_interval"]:
        raise ValueError("Log every allocation interval to check matching")
    first = run["history"][0]
    legs = np.asarray(first["full/step_heights"], np.float32)
    clips = np.asarray(first["clip/step_heights"], np.float32)
    walking = np.array([name.endswith(" walk") for name in run["tasks"]])
    if clips[walking].any():
        raise ValueError("Expected zero step height for walking references")
    eligible = (clips != 0) | (walking & ~held)
    courses = np.array([name.endswith(" course") for name in run["tasks"]])
    if not eligible.any() or eligible[held | courses].any() or legs[held | ~courses].any():
        raise ValueError("Invalid matching library or terrain")
    # Count ordered pairs won by each clip. Use the same precision as the training geometry.
    target = legs.reshape(-1, 1)
    candidates = clips[eligible]
    fixed_walk = config.get("fixed_walk", False)
    if fixed_walk and (config["shuffle_allocation"] or not walking[eligible].any()):
        raise ValueError("Expected unshuffled walking references for the static control")
    magnitude = np.abs(target) + np.abs(candidates)
    distance = np.abs(target - candidates) / np.where(magnitude == 0, np.float32(1), magnitude)
    score = 1 - distance
    higher = score[:, :, None] > score[:, None, :]
    tied = score[:, :, None] == score[:, None, :]
    votes = (2 * higher.sum(2) + tied.sum(2)) / len(candidates) ** 2
    uniform = np.full(len(candidates), 1 / len(candidates))
    expected = uniform
    for row in run["history"]:
        weights = np.asarray(row["task_shares"])[1]
        observed = weights[eligible]
        if config["shuffle_allocation"]:
            observed, expected = np.sort(observed), np.sort(expected)
        if weights[~eligible].any() or not np.allclose(observed, expected, atol=1e-6):
            raise ValueError(f"Tracking weights disagree with prior failures at update {row['iteration']}")
        failed = np.asarray(row["full/failed_legs"])
        losses = np.array(row["full/episodes"]) @ (1 - np.array(row["full/completion"]))
        if failed[held | ~courses].any() or (failed < 0).any() or failed.sum() != round(losses):
            raise ValueError(f"Invalid failed leg counts at update {row['iteration']}")
        expected = failed.ravel() @ votes / failed.sum() if failed.any() else uniform
        if fixed_walk:
            # A non-walk wins only if both draws are non-walks. Split each group's
            # probability equally among its members, even in a block with no losses.
            fraction = walking[eligible].mean()
            expected = (1 - fraction + walking[eligible]) / len(candidates)


def hold_rates(row, i, hits, stable):
    """Unconditional rates of holding for a second at any point and subsequently failing."""
    settled = np.asarray(row["eval/settled"][i])[[0, 4]]
    lost = np.asarray(row["eval/lost_finish"][i])[[0, 4]]
    retained = settled - lost
    if not ((lost >= 0) & (lost <= 32 - hits) & (stable <= retained) & (retained <= hits)).all():
        raise ValueError(f"Inconsistent hold outcomes for task {i}")
    return [settled.sum() / 64, lost.sum() / 64]


def read_family(path: Path, checkpoint: str, trained: set[str], numbers: range, *, with_holds=False, fine=False):
    """Average nominal and displaced starts equally after checking first-episode and safety settings."""
    report = json.loads(path.read_text())
    config = report["args"]
    check_frequency(report, path, fine)
    if not config["frozen"] or not config["first_episode"] or config["ladder"] != "0,4":
        raise ValueError(f"Expected frozen first episodes from both starts in {path}")
    if Path(config["load"]).name != checkpoint or config["deadline"] != "total" or config["segment"] != 12:
        raise ValueError(f"Incorrect checkpoint or course deadline in {path}")
    if (config["unsafe_limit"], config["impact_limit"], config["contact_grace"]) != (300, 1500, 10):
        raise ValueError(f"Inconsistent contact limits in {path}")
    (row,) = report["history"]
    rows = []
    for number in numbers:
        task = f"climb_{number} z0.8 course"
        i = report["tasks"].index(task)
        if task in trained or report["seen"][i] or row["eval/episodes"][i] != [32, 0, 0, 0, 32]:
            raise ValueError(f"Unbalanced or overlapping evaluation for {task} in {path}")
        hits = np.rint(32 * np.asarray(row["eval/tasks"][i])[[0, 4]]).astype(int)
        stable = np.asarray(row["eval/stable_finishes"][i])[[0, 4]]
        ends = np.asarray(report["ends"][i])
        if (stable < 0).any() or (stable > hits).any() or ends[:, 0].sum() != hits.sum() or ends.sum() != 64:
            raise ValueError(f"Invalid outcome totals for {task} in {path}")
        rows.append([hits.sum() / 64, stable.sum() / 64, hits[0] / 32, hits[1] / 32])
        if with_holds:
            rows[-1].extend(hold_rates(row, i, hits, stable))
    # The standard evaluation never intervenes on the initial state, controller or reward.
    if config.pop("drop_probe", None) is not None or config.pop("drop_distance", None) is not None:
        raise ValueError(f"Unexpected drop probe during evaluation in {path}")
    if config.pop("contact_regions", False):
        raise ValueError(f"Use standard evaluations for the main comparison in {path}")
    interventions = (
        "shuffle_tracking_only",
        "quiet_finish",
        "vary_walk_distance",
        "fixed_walk",
        "finish_clock",
        "vary_landings",
        "preserve_walk_share",
    )
    if any(config.pop(key, False) for key in interventions):
        raise ValueError(f"Unexpected training condition during evaluation in {path}")
    return np.asarray(rows), {k: v for k, v in config.items() if k not in ("load", "out", "course_trace")}


def collect(
    folder: Path,
    methods: list[str],
    seeds: list[int],
    confirmation: bool,
    *,
    finish_clock=None,
    near=False,
    walk_holdout=False,
):
    """Keep training conditions, evaluation settings and task splits matched within a study."""
    if len(set(seeds)) != len(seeds) or len(seeds) < 2 or len(set(methods)) != len(methods) or len(methods) < 2:
        raise ValueError("Provide at least two distinct seeds and two distinct methods without repetitions")
    families = {
        "combined": ("mixed_test" if confirmation else "mixed", 8700 if confirmation else 8200, 24),
        "horizontal": ("test" if confirmation else "dev", 8000 if confirmation else 6400, 24 if confirmation else 4),
        "tower": ("test" if confirmation else "dev", 8100 if confirmation else 6500, 24 if confirmation else 4),
    }
    if near:
        families["combined_near"] = (
            "mixed_near_test" if confirmation else "mixed_near",
            8800 if confirmation else 8300,
            24,
        )
    if walk_holdout:
        if confirmation or near or finish_clock is not None:
            raise ValueError("Use the independent walking allocation layouts alone")
        families = {
            "combined": ("walk_mixed_test", 9400, 24),
            "horizontal": ("walk_test", 9200, 24),
            "tower": ("walk_test", 9300, 24),
        }
    conditions = {}
    rates = {key: [] for key in families}
    for method in methods:
        for seed in seeds:
            name = f"{method}_s{seed}"
            settings, trained = training_settings(folder / f"{name}.json", seed)
            if walk_holdout:
                if settings.pop("finish_clock", False) or settings.pop("vary_landings", False):
                    raise ValueError("Expected fixed targets and segment timing for the walking allocation comparison")
                if not settings["solid_boxes"] or settings["deadline"] != "segment" or settings["eval_envs"] != 1360:
                    raise ValueError(f"Unexpected training conditions for {name}")
            if finish_clock is not None and settings.pop("finish_clock", False) != finish_clock:
                raise ValueError(f"Unexpected finish clock for {name} in {folder}")
            if conditions.setdefault("training", (settings, trained)) != (settings, trained):
                raise ValueError(f"Training settings differ for {name}")
            for family, (suffix, first, count) in families.items():
                values, audit = read_family(
                    folder / f"{name}.{suffix}.json",
                    f"{name}.pt",
                    trained,
                    range(first, first + count),
                    with_holds=finish_clock is not None,
                )
                if walk_holdout:
                    expected = (214, 1600) if family == "combined" else (213, 3136)
                    if (audit["seed"], audit["eval_envs"]) != expected:
                        raise ValueError(f"Wrong evaluation conditions for {name} on {family}")
                if settings.get("solid_boxes", False) != audit.get("solid_boxes", False):
                    raise ValueError(f"Training and evaluation terrain colliders differ for {name}")
                if conditions.setdefault(family, audit) != audit:
                    raise ValueError(f"Evaluation settings differ for {family} in {name}")
                if family == "combined_near":
                    expected = conditions["combined"].copy()
                    for key in ("courses", "holdout_clips"):
                        expected[key] = ",".join(str(int(n) + 100) for n in expected[key].split(","))
                    if audit != expected:
                        raise ValueError(f"Closer landings require matched combined evaluations for {name}")
                rates[family].append(values)
    return conditions, {
        family: np.stack(rows).reshape(len(methods), len(seeds), *rows[0].shape) for family, rows in rates.items()
    }


def allocation_effects(scores: dict[str, np.ndarray]):
    """Within-seed and within-layout effects of adaptive clip selection with each goal sampler."""
    uniform = scores["deficit_clips"] - scores["uniform"]
    adaptive = scores["deficit"] - scores["deficit_practice"]
    yield "tracking effect under uniform practice", uniform
    yield "tracking effect under adaptive practice", adaptive
    yield "interaction", adaptive - uniform
    if "deficit_clips_shuffled" in scores:
        gap = scores["deficit_clips"] - scores["deficit_clips_shuffled"]
        yield "tracking effect vs shuffled under uniform practice", gap


def combined_outcomes(ends: np.ndarray, hits: np.ndarray, lost: np.ndarray, starts: int):
    """Partition all starts without conditioning on survival through the preceding stages."""
    losses, _ = mixed_losses(ends, hits, starts)
    if lost.shape != hits.shape or (lost < 0).any() or (lost > losses[:, 6]).any():
        raise ValueError("Losses after a hold must be a subset of tower losses")
    up = losses[:, :6:2].sum(1)
    down = losses[:, 1:6:2].sum(1)
    return np.column_stack((up, down, losses[:, 6] - lost, lost, hits)) / starts


def breakdown(
    folder: Path, methods: list[str], seeds: list[int], confirmation: bool, *, near=False, walk_holdout=False
):
    """Compare failure stages using common layout and seed indices for all outcomes."""
    _, rates = collect(folder, methods, seeds, confirmation, near=near, walk_holdout=walk_holdout)
    combined = rates["combined_near" if near else "combined"]
    first = (8700 if confirmation else 8200) + (100 if near else 0)
    suffix = ("mixed_near" if near else "mixed") + ("_test" if confirmation else "")
    if walk_holdout:
        first, suffix = 9400, "walk_mixed_test"
    rows = []
    for i, method in enumerate(methods):
        for j, seed in enumerate(seeds):
            path = folder / f"{method}_s{seed}.{suffix}.json"
            data = json.loads(path.read_text())
            (row,) = data["history"]
            indices = [data["tasks"].index(f"climb_{n} z0.8 course") for n in range(first, first + 24)]
            lost = []
            for k in indices:
                hits = np.rint(32 * np.asarray(row["eval/tasks"][k])[[0, 4]])
                stable = np.asarray(row["eval/stable_finishes"][k])[[0, 4]]
                lost.append(round(64 * hold_rates(row, k, hits, stable)[1]))
            ends = np.asarray(data["ends"])[indices]
            finished = np.rint(64 * combined[i, j, :, 0])
            rows.append(combined_outcomes(ends, finished, np.asarray(lost), 64))
    return np.stack(rows).reshape(len(methods), len(seeds), 24, 5)


def compare(folder: Path, methods: list[str], seeds: list[int], confirmation: bool, *, walk_holdout=False):
    """Report per-seed rates and paired differences with descriptive intervals."""
    _, rates = collect(folder, methods, seeds, confirmation, walk_holdout=walk_holdout)
    print(f"Seeds {seeds}. Paired changes vs {methods[0]} in percentage points. Intervals resample seeds and layouts.")
    for family, values in rates.items():
        print(f"{family} ({values.shape[2]} layouts)")
        for name, scores in zip(methods, values, strict=True):
            total, held, nominal, displaced = scores.mean((0, 1))
            per_seed = " ".join(f"{v:.1%}" for v in scores[:, :, 0].mean(1))
            print(f"  {name} {total:.1%}, held {held:.1%}, nominal {nominal:.1%}, displaced {displaced:.1%}")
            print(f"    completion by seed {per_seed}")
            if name != methods[0]:
                delta = 100 * (scores[:, :, 0] - values[0, :, :, 0])
                lower, upper = crossed_interval(delta)
                print(f"    mean change {delta.mean():+.1f} (95% interval {lower:+.1f} to {upper:+.1f})")
        if {"deficit_clips", "uniform", "deficit", "deficit_practice"}.issubset(methods):
            by_method = dict(zip(methods, values[..., 0], strict=True))
            for label, effect in allocation_effects(by_method):
                lower, upper = crossed_interval(100 * effect)
                paired = " ".join(f"{value:+.1f}" for value in 100 * effect.mean(1))
                print(
                    f"  {label} {100 * effect.mean():+.1f} (95% interval {lower:+.1f} to {upper:+.1f}) by seed {paired}"
                )


def compare_clocks(folder, finish_folder, methods, seeds, confirmation):
    """Pair on method, seed, layout and start distribution before resampling."""
    settings, original = collect(folder, methods, seeds, confirmation, finish_clock=False)
    other, extended = collect(finish_folder, methods, seeds, confirmation, finish_clock=True)
    if settings != other:
        raise ValueError("Clock comparison has unmatched training tasks, settings or evaluations")
    print(f"Seeds {seeds}. Changes from segment timing to the remaining course budget in percentage points.")
    for family, before in original.items():
        after = extended[family]
        print(f"{family} ({before.shape[2]} layouts)")
        for i, label in ((0, "completion"), (1, "held at finish"), (4, "ever held"), (5, "lost after hold")):
            print(f"  {label} per start")
            delta = 100 * (after[..., i] - before[..., i])
            for name, paired in zip(["mean", *methods], [delta.mean(axis=0), *delta], strict=True):
                lower, upper = crossed_interval(paired)
                by_seed = " ".join(f"{value:+.1f}" for value in paired.mean(axis=1))
                print(f"    {name} {paired.mean():+.1f} (95% interval {lower:+.1f} to {upper:+.1f}) by seed {by_seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--walk_holdout", action="store_true", help="Use the walking allocation follow-up only")
    parser.add_argument("--finish_folder", type=Path)
    parser.add_argument("--breakdown", action="store_true")
    parser.add_argument("--near", action="store_true", help="Use the 52 cm targets in the combined breakdown")
    args = parser.parse_args()
    if args.walk_holdout and (args.confirmation or args.near or args.finish_folder):
        parser.error("Use --walk_holdout alone or with --breakdown")
    if args.near and not args.breakdown:
        parser.error("Use --near with --breakdown")
    if args.breakdown:
        if args.finish_folder:
            parser.error("Give one training folder at a time for the combined breakdown")
        values = breakdown(
            args.folder, args.methods, args.seeds, args.confirmation, near=args.near, walk_holdout=args.walk_holdout
        )
        print(f"Seeds {args.seeds}. All starts. Percentage point changes vs {args.methods[0]}.")
        print("The four losses and completion sum to 100%. Positive loss changes indicate more failures.")
        for i, label in enumerate(("Box ascent", "Box descent", "Tower before hold", "After hold", "Completion")):
            print(label)
            for name, scores in zip(args.methods, values[..., i], strict=True):
                delta = 100 * (scores - values[0, ..., i])
                low, high = crossed_interval(delta)
                by_seed = " ".join(f"{value:.1%}" for value in scores.mean(1))
                change = f"{delta.mean():+.1f} [{low:+.1f}, {high:+.1f}]"
                print(f"  {name} {scores.mean():.1%} by seed {by_seed}, change {change}")
    elif args.finish_folder is None:
        compare(args.folder, args.methods, args.seeds, args.confirmation, walk_holdout=args.walk_holdout)
    else:
        compare_clocks(args.folder, args.finish_folder, args.methods, args.seeds, args.confirmation)
