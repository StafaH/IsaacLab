# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Audit G1 course motion before arrival on the first replica of each layout and start.

Pass a directory containing only the reference 30 Hz G1 CSVs, the evaluation motion
directory and COURSE_TRACE files from audit_courses.sh. Use separate reference recordings
for an independent comparison. Every attempt, including failures, contributes one row.
Report completion from the full evaluation alongside these kinematic diagnostics. A short
or stationary attempt can be close to a standing reference while accomplishing very little.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def sequences(joints: np.ndarray) -> np.ndarray:
    """Sample five poses 100 ms apart along each 400 ms interval, without crossing clip boundaries."""
    if len(joints) < 13:
        return np.empty((0, 5 * joints.shape[1]), dtype=joints.dtype)
    windows = np.lib.stride_tricks.sliding_window_view(joints, 13, axis=0)
    return np.ascontiguousarray(windows[::3, :, ::3].reshape(-1, 5 * joints.shape[1]))


def sequence_error(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Find one complete reference interval per query, returning RMS joint error in degrees."""
    if not len(bank):
        raise ValueError("No reference intervals available")
    reference = np.sum(bank**2, axis=1)
    result = np.empty(len(query))
    for start in range(0, len(query), 256):
        part = query[start : start + 256]
        distance = -2 * (part @ bank.T)
        distance += reference
        nearest = np.argmin(distance, axis=1)
        result[start : start + len(part)] = np.sqrt(np.mean((part - bank[nearest]) ** 2, axis=1))
    return np.rad2deg(result)


def approach_length(frames, waypoints):
    """Stop at the first upright arrival at the last target, even if the eventual hold fails."""
    delta = frames[:, :3] - waypoints[-1, :3]
    upright = 1 - 2 * (frames[:, 3:5] ** 2).sum(axis=1) > 0.90
    near = (np.linalg.norm(delta[:, :2], axis=1) < 0.30) & (abs(delta[:, 2]) < 0.15)
    arrived = (frames[:, 36] == len(waypoints) - 2) & upright & near
    return int(arrived.argmax()) if arrived.any() else len(frames)


def backward_lean(quat: np.ndarray):
    """Fraction of frames with the pelvis forward axis more than 15 degrees above horizontal."""
    x, y, z, w = quat.T
    forward_z = 2 * (x * z - w * y)
    return float((forward_z > np.sin(np.deg2rad(15))).mean())


def summarize(joints, names, bank, quat):
    """Keep temporal similarity, range excursions and actual movement separate."""
    if not len(joints):
        raise ValueError("Expected at least one pose")
    angles = np.rad2deg(joints)
    shoulders = [i for i, name in enumerate(names) if name.endswith("shoulder_roll_joint")]
    wrists = [i for i, name in enumerate(names) if "_wrist_" in name]
    spread = (angles[:, names.index("left_hip_roll_joint")] > 20) & (
        angles[:, names.index("right_hip_roll_joint")] < -20
    )
    error = sequence_error(sequences(joints), bank)
    return {
        "frames": len(joints),
        "intervals": len(error),
        "median_rms_deg": float(np.median(error)) if len(error) else None,
        "shoulder_over_90": float((np.abs(angles[:, shoulders]) > 90).any(1).mean()),
        "wrist_over_80": float((np.abs(angles[:, wrists]) > 80).any(1).mean()),
        "both_hips_out_20": float(spread.mean()),
        "pelvis_back_15": backward_lean(quat),
        "joint_rad_s": float(np.abs(np.diff(joints, axis=0)).mean() * 30) if len(joints) > 1 else None,
        "joint_rad_s2": float(np.abs(np.diff(joints, n=2, axis=0)).mean() * 900) if len(joints) > 2 else None,
    }


def audit(path, courses, names, bank):
    """Measure all recorded first attempts on the 0 and 4 start ladder in a standard course evaluation."""
    data = np.load(path)
    if not np.isclose(data["step_dt"], 1 / 30) or set(data["rung"]) != {0, 4}:
        raise ValueError("Expected a 30 Hz course trace with nominal and displaced starts")
    columns = [7 + data["joint_names"].tolist().index(name) for name in names]
    frames = data["frames"]
    rows = []
    for i, task in enumerate(data["task_names"][data["eval_task"]]):
        clip, level, kind = task.split()
        if kind != "course":
            continue
        stem = f"{clip}_{level}"
        course = json.loads((courses / f"{stem}.json").read_text())["course"]
        poses = np.loadtxt(courses / f"{stem}.csv", delimiter=",")
        waypoints = poses[course["first"] :: course["stride"]][: course["waypoints"]]
        sample = frames[: data["length"][i], i]
        if not len(sample) or not np.isfinite(sample[:, :37]).all():
            raise ValueError(f"Missing or invalid state for {task}")
        end = approach_length(sample, waypoints)
        rows.append(
            {
                "layout": int(clip.split("_")[1]),
                "rung": int(data["rung"][i]),
                "success": bool(data["success"][i]),
                "arrived": end < len(sample),
                "approach": summarize(sample[:end, columns], names, bank, sample[:end, 3:7]),
                "hold": (
                    summarize(sample[-30:, columns], names, bank, sample[-30:, 3:7]) if data["stable"][i] else None
                ),
            }
        )
    if not rows:
        raise ValueError(f"No course attempts in {path}")
    return rows


if __name__ == "__main__":
    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("courses", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    files = sorted(args.references.glob("*.csv"))
    clips = [np.loadtxt(path, delimiter=",", dtype=np.float32)[:, 7:] for path in files]
    if not clips or any(clip.shape[1] != len(CSV_JOINTS) for clip in clips):
        parser.error("Supply 30 Hz G1 reference CSVs with seven root coordinates and 29 joints")
    bank = np.concatenate([sequences(clip) for clip in clips])
    results = {str(path): audit(path, args.courses, CSV_JOINTS, bank) for path in args.traces}
    print(
        json.dumps(
            {"references": [path.name for path in files], "intervals": len(bank), "results": results}, allow_nan=False
        )
    )
