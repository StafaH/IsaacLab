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
Add --reserved_drops to include REPLICATION=drops_test replays in a separate probe directory.
Use --clearance_curve with the reserved drops to include 37, 67, 82 and 105 cm targets.
For development, --motions points to paired_drops/motions for optional 52 cm trajectory diagnostics.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from score_courses import score_drops
from score_study import collect, crossed_interval

METHODS = ["deficit", "deficit_practice", "deficit_goal"]
STANDARD_CM = (90, 52, 11)
INTERPOLATION_CM = (37, 52, 67, 82)
CURVE_CM = (11, *INTERPOLATION_CM, 90, 105)


def approach(xy: np.ndarray, box: dict, distance: float, radius: float):
    """Return forward speed at the first pelvis crossing and any overshoot in the first two seconds.

    Input is a single standing-start trajectory sampled at 30 Hz and cut at its terminal step.
    A missing crossing has no speed. Early failures are still counted in the overshoot denominator.
    """
    forward = np.array([np.cos(box["yaw"]), np.sin(box["yaw"])])
    path = (xy - box["centre"][:2]) @ forward - box["size"][0] / 2
    if not len(path) or path[0] >= 0 or not np.isfinite(path).all():
        raise ValueError("Expected a finite approach starting behind the far face")
    crossed = np.flatnonzero(path >= 0)
    speed = np.nan
    if len(crossed) and crossed[0] >= 3:
        i = crossed[0]
        speed = (path[i] - path[i - 3]) / 0.1
    return speed, bool((path[:60] > distance + radius).any())


def read_approach(path: Path, motions: Path):
    """Read just the first top reset on each 58 cm drop."""
    config = json.loads(path.with_suffix(".json").read_text())["args"]
    if not config["drop_audit"] or not config["frozen"] or config["drop_distance"] != 0.52 or config["radius"] != 0.3:
        raise ValueError(f"Expected frozen 52 cm drop tests in {path}")
    with np.load(path) as trace:
        if not np.isclose(trace["step_dt"], 1 / 30):
            raise ValueError(f"Expected 30 Hz poses in {path}")
        tasks = trace["task_names"][trace["eval_task"]]
        frames = trace["frames"]
        rows = []
        for layout in range(8600, 8624):
            slab, box = json.loads((motions / f"climb_{layout}_z0.8.json").read_text())["boxes"]
            if not np.isclose(box["size"][2] - slab["size"][2], 0.58):
                raise ValueError(f"Incorrect drop height on layout {layout}")
            (i,) = np.flatnonzero((tasks == f"climb_{layout} z0.8 course") & (trace["rung"] == 1))
            xy = frames[: trace["length"][i], i, :2]
            rows.append(approach(xy, box, config["drop_distance"], config["radius"]))
    return np.asarray(rows)


def report_approach(probes: Path, motions: Path, seeds: list[int]):
    """Match the layouts before measuring speed, keeping all starts in each overshoot count."""
    for seed in seeds:
        for method in METHODS:
            tag = f"{method}_s{seed}"
            paths = [probes / group / f"{tag}.d52.npz" for group in ("fixed", "varied")]
            if not any(path.exists() for path in paths):
                print(f"{tag} no paired trajectory recording")
                continue
            a, b = [read_approach(path, motions) for path in paths]
            usable = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
            speeds = [np.median(rows[usable, 0]) if usable.any() else np.nan for rows in (a, b)]
            print(
                f"{tag} forward speed at the edge on {usable.sum()} shared crossings, median speed in m/s"
                f" {speeds[0]:.2f} to {speeds[1]:.2f}, overshoot {a[:, 1].sum():.0f}/24 to {b[:, 1].sum():.0f}/24"
            )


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


def read_probes(
    folder: Path, training: Path, seeds: list[int], settings: dict, *, confirmation=False, targets=STANDARD_CM
):
    """Keep both starts and all distances for each policy. Validate the loaded checkpoint paths."""
    cells = []
    for method in METHODS:
        for seed in seeds:
            tag = f"{method}_s{seed}"
            distances = []
            for cm in targets:
                path = folder / f"{tag}.d{cm}.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    config, rates = score_drops(path, confirmation=confirmation)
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
    return np.stack(cells).reshape(len(METHODS), len(seeds), len(targets), 2, 24, 3)


def interpolated_stops(rates: np.ndarray):
    """Average four unseen distances within each method, training seed and footprint before resampling."""
    if rates.ndim != 6 or rates.shape[2:] != (len(CURVE_CM), 2, 24, 3):
        raise ValueError("Expected the full distance sweep at both drop heights and both starts")
    indices = [CURVE_CM.index(cm) for cm in INTERPOLATION_CM]
    # Height index 1 is the 58 cm drop. Outcome index 2 is completion from the standing start.
    return np.take(rates[:, :, :, 1, :, 2], indices, axis=2).mean(axis=2)


def report(label, before, after):
    print(label)
    for method, a, b in zip(METHODS, before, after, strict=True):
        print(f"  {method} fixed {a.mean():.1%}, varied {b.mean():.1%}")
    for name, difference in contrasts(before, after):
        lower, upper = crossed_interval(100 * difference)
        seeds = " ".join(f"{value:+.1f}" for value in 100 * difference.mean(axis=1))
        print(f"  {name} {100 * difference.mean():+.1f} (95% interval {lower:+.1f} to {upper:+.1f}) by seed {seeds}")


def compare(
    fixed: Path,
    varied: Path,
    probes: Path,
    seeds: list[int],
    *,
    confirmation: bool,
    near: bool,
    reserved_drops=False,
    clearance_curve=False,
):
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
    if not confirmation or reserved_drops:
        settings = {}
        targets = CURVE_CM if clearance_curve else STANDARD_CM
        a = read_probes(probes / "fixed", fixed, seeds, settings, confirmation=confirmation, targets=targets)
        b = read_probes(probes / "varied", varied, seeds, settings, confirmation=confirmation, targets=targets)
        if clearance_curve:
            report("58 cm drop, top start, mean over 37/52/67/82 cm", interpolated_stops(a), interpolated_stops(b))
        for cm in CURVE_CM if clearance_curve else (52, 90, 11):
            d = targets.index(cm)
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
    parser.add_argument("--motions", type=Path)
    parser.add_argument("--reserved_drops", action="store_true")
    parser.add_argument("--clearance_curve", action="store_true")
    args = parser.parse_args()
    if args.motions and args.confirmation:
        parser.error("Drop traces are development diagnostics only")
    if args.reserved_drops and not args.confirmation:
        parser.error("Use --confirmation to evaluate the reserved drops")
    if args.clearance_curve and not args.reserved_drops:
        parser.error("The distance sweep requires --reserved_drops")
    compare(
        args.fixed,
        args.varied,
        args.probes,
        args.seeds,
        confirmation=args.confirmation,
        near=args.near,
        reserved_drops=args.reserved_drops,
        clearance_curve=args.clearance_curve,
    )
    if args.motions:
        report_approach(args.probes, args.motions, args.seeds)
