# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Measure load-bearing hand use separately from reaching a G1 course waypoint.

Pass the evaluation motion folder, G1 rubber USD and one or more COURSE_TRACE files.
One row per attempted tall ascent, including falls, is returned for each recorded
trajectory. A hand must press down on the destination surface before a foot loads it.
A trace of force magnitudes alone cannot establish the direction of support.
Use --climb_references with 30 Hz G1 CSVs to compare upper-foot transfers with
the same set of climbs regardless of hand use.
Use --source_clips with a single-box --trace to check the original motion tasks at
nominal and displaced starts. A source tracker has a reference input throughout.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from course_support import CONTACT_LINKS, LOAD, MIN_RISE, PAD_RADIUS, SAMPLES, SupportHistory, ledges
from make_ledge_practice import approach_face
from parkour_clips import link_poses
from score_motion import sequence_error, sequences


def ordered_support(hands, feet, height, force):
    """Measure continuous contact, retaining only runs starting with support before first foot load.

    Count an interval once if either hand carries load. Sum the signed change in pelvis
    height on these intervals so that bouncing in place cannot accumulate upward travel.
    """
    n = len(height)
    first = int(feet.argmax()) if feet.any() else n
    kept = np.zeros_like(hands)
    all_presses = np.zeros_like(hands)
    for side in range(2):
        change = np.diff(hands[:, side].astype(int), prepend=0, append=0)
        for start, end in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1), strict=True):
            if end - start >= SAMPLES:
                all_presses[start:end, side] = True
            if min(first, end) - start >= SAMPLES:
                kept[start:end, side] = True
    shared = (kept[1:] & kept[:-1]).any(1)
    with_reloads = (all_presses[1:] & all_presses[:-1]).any(1) & kept.any()
    both = kept.all(1)
    return {
        "touched": bool(hands[:first].any()),
        "supported": bool(kept.any()),
        "bilateral": bool(n >= SAMPLES and np.lib.stride_tricks.sliding_window_view(both, SAMPLES).all(1).any()),
        "support_intervals": int(shared.sum()),
        "supported_rise_m": float(np.diff(height)[shared].sum()),
        "rise_with_reloads_m": float(np.diff(height)[with_reloads].sum()),
        "peak_hand_n": float(force.max(initial=0)),
        "first_hand": int(kept.any(1).argmax()) if kept.any() else None,
        "first_foot": first if first < n else None,
    }


def measure_leg(edge, points, vertical, height):
    """Screen world vertical loads by top-face geometry at the same control frame."""
    delta = points - edge[:3]
    x, y = edge[3:5]
    forward = delta[..., 0] * x + delta[..., 1] * y
    lateral = delta[..., 1] * x - delta[..., 0] * y
    on_top = (forward[:, :2] >= 0) & (forward[:, :2] < 0.55) & (np.abs(lateral[:, :2]) < 0.60)
    hands = on_top & (np.abs(delta[:, :2, 2] - PAD_RADIUS) < 0.03) & (vertical[:, :2] >= LOAD)
    feet = (forward[:, 2:] > -0.14) & (np.abs(delta[:, 2:, 2]) < 0.16) & (vertical[:, 2:] >= LOAD)
    return ordered_support(hands, feet.any(1), height, vertical[:, :2])


def all_starts(path, motions):
    """Report all initial trials, including failed approaches that never encounter a tall step."""
    data = np.load(path)
    if "support_values" not in data or tuple(data["support_fields"]) != SupportHistory.fields:
        raise ValueError("Record the evaluation with --support_audit")
    tasks, rung = data["support_task"], data["support_rung"]
    last, success, values = data["support_last"], data["support_success"], data["support_values"]
    reloads = data.get("support_lift_with_reloads")
    if reloads is not None and (reloads.shape != values.shape[:2] or not np.isfinite(reloads).all()):
        raise ValueError("Invalid hand support history for renewed pressure")
    stable = data["support_stable"]
    if not np.isfinite(values).all() or (last < 0).any() or not np.isclose(data["step_dt"], 1 / 30):
        raise ValueError("Expected complete 30 Hz contact records")
    rows = []
    for task, name in enumerate(data["task_names"]):
        clip, level, kind = name.split()
        if kind != "course":
            continue
        layout = json.loads((motions / f"{clip}_{level}.json").read_text())
        route = layout["course"]
        points = np.loadtxt(motions / f"{clip}_{level}.csv", delimiter=",")
        poses = points[route["first"] :: route["stride"]][: route["waypoints"]]
        required = np.flatnonzero(ledges(layout, poses)[1:, 5] >= MIN_RISE)
        for i in np.flatnonzero(tasks == task):
            if rung[i] not in (0, 4):
                raise ValueError("Expected nominal and displaced full-course starts")
            legs = np.flatnonzero(values[i, :, 0])
            if not np.array_equal(legs, required[required <= last[i]]):
                raise ValueError(f"Recorded ledges disagree with geometry on {name}, trial {i}")
            attempts = []
            for leg in legs:
                rise, touched, supported, both, intervals, lift, peak = values[i, leg]
                attempts.append(
                    {
                        "leg": int(leg),
                        "height_m": float(rise),
                        "cleared": bool(last[i] > leg or success[i]),
                        "touched": bool(touched),
                        "supported": bool(supported),
                        "bilateral": bool(both),
                        "support_intervals": int(intervals),
                        "supported_rise_m": float(lift),
                        "peak_hand_n": float(peak),
                        **({"rise_with_reloads_m": float(reloads[i, leg])} if reloads is not None else {}),
                    }
                )
            rows.append(
                {
                    "world": int(i),
                    "layout": int(clip.split("_")[1]),
                    "rung": int(rung[i]),
                    "finished": bool(success[i]),
                    "stable": bool(stable[i]),
                    "required": int(len(required)),
                    "attempts": attempts,
                }
            )
    return rows


def pad_mounts(robot):
    """Read the two pad offsets from the same G1 asset used to generate the trace."""
    from pxr import UsdGeom

    mounts = []
    for name in CONTACT_LINKS[:2]:
        wrist = robot.GetDefaultPrim().GetChild(name)
        pad = wrist.GetChild("rubber_hand")
        if not pad or not np.isclose(UsdGeom.Sphere(pad).GetRadiusAttr().Get(), PAD_RADIUS):
            raise ValueError("Expected the G1 rubber wrist pad asset")
        transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(pad, wrist)
        mounts.append(np.asarray(transform.ExtractTranslation()))
    return mounts


def first_attempt(done, completed):
    """Pair the terminal outcome with the preceding poses. The terminal pose is already a reset."""
    if not done.any():
        raise ValueError("Increase --video_steps to cover the first attempt in every evaluation world")
    end = int(done.argmax())
    return end, bool(completed[end])


def source_edge(layout, start_xy):
    """Use the actual top face, even when neither hand in the demonstration touches the platform."""
    box, axis, inward = approach_face(layout, start_xy)
    lip = np.array(box["centre"][:2]) - 0.5 * box["size"][axis] * inward
    top = box["centre"][2] + box["size"][2] / 2
    slab = max((b["centre"][2] + b["size"][2] / 2 for b in layout["boxes"] if b is not box), default=0.0)
    return np.array([*lip, top, *inward, top - slab])


def push_motion(poses, reference, limits, first_hand, first_foot):
    """Compare the press with the training clip, separately from held-out course motion.

    Include 0.4 seconds on each side of the hand-to-foot transfer. Report missing measurements for
    incomplete transfers. Each 0.4 second window matches one full window of the original ascent.
    """
    if first_hand is None or first_foot is None or first_foot <= first_hand:
        return None
    section = poses[max(0, first_hand - 12) : first_foot + 13]
    windows = sequences(section)
    if not len(windows):
        return None
    error = sequence_error(windows, sequences(reference))
    excess = np.maximum(section - limits[:, 1], limits[:, 0] - section)
    return {
        "frames": len(section),
        "windows": len(windows),
        "mean_rms_deg": float(error.mean()),
        "limit_frames_over_0.01_rad": int(np.sum((excess > 0.01).any(1))),
        "max_excess_deg": float(np.rad2deg(excess.max(initial=0))),
    }


def source_clips(path, motions, usd):
    """Reconstruct ordered support in single-obstacle trials at the source clip's own height."""
    from pxr import Usd

    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    robot = Usd.Stage.Open(str(usd))
    mounts = pad_mounts(robot)
    data = np.load(path)
    if "normal_z" not in data or "goal_completed" not in data or not np.isclose(data["step_dt"], 1 / 30):
        raise ValueError("Expected a 30 Hz --trace with signed normal forces and goal outcomes")
    names = data["task_names"].tolist()
    edges = {}
    for index, name in enumerate(names):
        clip, level, kind = name.split()
        if kind != "up":
            continue
        path = Path(motions) / f"{clip}_{level}"
        layout = json.loads(Path(f"{path}.json").read_text())
        start_xy = np.loadtxt(f"{path}.csv", delimiter=",", max_rows=1)[:2]
        edges[index] = source_edge(layout, start_xy)
    links = [data["contact_names"].tolist().index(name) for name in CONTACT_LINKS]
    joints = [data["joint_names"].tolist().index(name) for name in CSV_JOINTS]
    root, q, loads = data["root"], data["joint_pos"], data["normal_z"]
    done, completed, origin = data["done"], data["goal_completed"], data["origin"]
    if "joint_pos_limits" in data and "clip_joint_pos" in data:
        reference = data["clip_joint_pos"][:, data["moved"]][:, joints]
        limits = data["joint_pos_limits"][joints]
        tasks = data["tasks"]
    else:
        reference = None
    rows = []
    for i, (task, rung) in enumerate(zip(data["eval_task"], data["rung"], strict=True)):
        if task not in edges or rung not in (0, 4):
            continue
        end, success = first_attempt(done[:, i], completed[:, i])
        state = np.concatenate((root[:end, i], q[:end, i][:, joints]), axis=1)
        state[:, :3] -= origin[i]
        force = loads[:end, i][:, links]
        if not np.isfinite(state).all() or not np.isfinite(force).all():
            raise ValueError(f"Invalid poses or loads for {names[task]}")
        positions = np.empty((end, len(links), 3))
        if end:
            for j, (p, r) in enumerate(link_poses(robot, state, CONTACT_LINKS)):
                positions[:, j] = p + r.apply(mounts[j]) if j < 2 else p
        outcome = measure_leg(edges[task], positions, force, state[:, 2])
        if reference is not None:
            _, start, goal, _ = tasks[task]
            outcome["push_motion"] = push_motion(
                state[:, 7:], reference[start : goal + 1], limits, outcome["first_hand"], outcome["first_foot"]
            )
        rows.append({"id": i, "task": names[task], "rung": int(rung), "n": end, "success": success, **outcome})
    if not rows:
        raise ValueError("No nominal or displaced starts on a source ascent")
    return rows


def foot_transfer(joints, first_foot, bank, names, limits=None, *, leg_start=0):
    """Compare 0.8 seconds either side of upper-foot load, regardless of hand use.

    Use episode coordinates, including frames from adjacent legs of the same attempt.
    Return missing for incomplete windows. All joints share the nearest reference
    sequence so a mismatched arm or leg cannot be matched to another phase.
    """
    if first_foot is None:
        return None
    center = leg_start + first_foot
    if center < 24 or center + 24 >= len(joints):
        return None
    section = joints[center - 24 : center + 25]
    windows = sequences(section)
    distance = np.sum(bank**2, axis=1) - 2 * windows @ bank.T
    nearest = bank[distance.argmin(axis=1)]
    delta = np.rad2deg(windows - nearest).reshape(len(windows), len(names), 5)
    errors = np.sqrt(np.mean(delta**2, axis=(0, 2)))
    worst = int(errors.argmax())
    result = {
        "mean_rms_deg": float(np.sqrt(np.mean(delta**2, axis=(1, 2))).mean()),
        "worst_joint": str(names[worst]),
        "worst_joint_rms_deg": float(errors[worst]),
        "peak_joint_rad_s": float(np.abs(np.diff(section, axis=0)).max() * 30),
    }
    if limits is not None:
        excess = np.maximum(section - limits[:, 1], limits[:, 0] - section)
        result["max_excess_deg"] = float(np.rad2deg(excess.max(initial=0)))
    return result


def check_trace(path, motions, robot, bank=None):
    """Reconstruct wrist pads from the asset and poses, independently of the training reward history."""
    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    data = np.load(path)
    if "vertical_forces" not in data or not np.isclose(data["step_dt"], 1 / 30):
        raise ValueError("Expected 30 Hz traces with signed vertical forces")
    order = [data["vertical_links"].tolist().index(name) for name in CONTACT_LINKS]
    joints = list(range(7)) + [7 + data["joint_names"].tolist().index(name) for name in CSV_JOINTS]
    limits = data["joint_pos_limits"][np.array(joints[7:]) - 7] if "joint_pos_limits" in data else None
    mounts = pad_mounts(robot)
    frames = data["frames"]
    loads = data["vertical_forces"]
    rows = []
    for i, task in enumerate(data["task_names"][data["eval_task"]]):
        clip, level, kind = task.split()
        if kind != "course":
            continue
        layout = json.loads((motions / f"{clip}_{level}.json").read_text())
        route = layout["course"]
        points = np.loadtxt(motions / f"{clip}_{level}.csv", delimiter=",")
        poses = points[route["first"] :: route["stride"]][: route["waypoints"]]
        sample = frames[: data["length"][i], i]
        force = loads[: len(sample), i][:, order]
        if not len(sample) or not np.isfinite(sample[:, :37]).all() or not np.isfinite(force).all():
            raise ValueError(f"Missing pose or load for {task}")
        stages = sample[:, 36]
        if stages[0] or not np.isin(np.diff(stages), [0, 1]).all():
            raise ValueError("Expected continuous course attempts starting at the first leg")
        for leg, edge in enumerate(ledges(layout, poses)[1:]):
            if edge[5] < MIN_RISE or leg > stages[-1]:
                continue
            mask = stages == leg
            state = sample[mask][:, joints]
            parts = link_poses(robot, state, CONTACT_LINKS)
            positions = [p + r.apply(mounts[j]) if j < 2 else p for j, (p, r) in enumerate(parts)]
            outcome = measure_leg(edge, np.stack(positions, axis=1), force[mask], state[:, 2])
            if bank is not None:
                # A fast unsupported step can advance the waypoint within 0.8 seconds of foot load.
                outcome["foot_transfer"] = foot_transfer(
                    sample[:, joints[7:]], outcome["first_foot"], bank, CSV_JOINTS, limits, leg_start=mask.argmax()
                )
            rows.append(
                {
                    "world": i,
                    "layout": int(clip.split("_")[1]),
                    "rung": int(data["rung"][i]),
                    "leg": leg,
                    "height_m": float(edge[5]),
                    "cleared": bool(stages[-1] > leg or data["success"][i]),
                    "finished": bool(data["success"][i]),
                    **outcome,
                }
            )
    if not rows:
        raise ValueError("No eligible climbs in these traces")
    return rows


if __name__ == "__main__":
    from pxr import Usd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all_starts", action="store_true", help="Report all first episodes from --support_audit")
    mode.add_argument("--source_clips", action="store_true", help="Report single-obstacle attempts from --trace")
    mode.add_argument("--climb_references", type=Path, nargs="+", help="30 Hz climb CSVs in G1 joint order")
    args = parser.parse_args()
    if args.all_starts:
        reports = {str(path): all_starts(path, args.motions) for path in args.traces}
    elif args.source_clips:
        reports = {str(path): source_clips(path, args.motions, args.robot) for path in args.traces}
    else:
        robot = Usd.Stage.Open(str(args.robot))
        bank = None
        if args.climb_references:
            clips = [np.loadtxt(path, delimiter=",", ndmin=2) for path in args.climb_references]
            if any(c.shape[1] != 36 or len(c) < 13 or not np.isfinite(c).all() for c in clips):
                parser.error("Expected 13 or more poses per reference with seven root coordinates and 29 joints")
            bank = np.concatenate([sequences(clip[:, 7:]) for clip in clips])
        reports = {str(path): check_trace(path, args.motions, robot, bank) for path in args.traces}
    print(json.dumps(reports, indent=2, allow_nan=False))
