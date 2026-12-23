# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check foot penetration on the first replica of each layout and start in G1 course traces.

Pass the motion directory used for evaluation, the G1 USD and one or more COURSE_TRACE files.
Reports geometry at 30 Hz before a reset. Faster impacts can be missed. The duration of a
failed attempt can be much shorter than a successful one, so report exposure alongside flags.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from parkour_clips import foot_positions


def penetration(feet: np.ndarray, boxes: list[dict]):
    """Flag deep frames and the middle of each three-frame run for the same sole sphere.

    Use the highest horizontal face at least 30 mm in from its edges. Discard changes of
    supporting height and their immediate neighbors, and skip reset and ten grace frames.
    This is a geometric screen for feet below the support surface, independent of force.
    """
    points = feet.reshape(len(feet), -1, 3)
    surface = np.zeros(points.shape[:2])
    for box in boxes:
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        local = (points[..., :2] - box["centre"][:2]) @ np.array([[c, -s], [s, c]])
        inside = (np.abs(local) < np.array(box["size"][:2]) / 2 - 0.03).all(-1)
        surface[inside] = np.maximum(surface[inside], box["centre"][2] + box["size"][2] / 2)
    deep = np.zeros_like(surface, dtype=bool)
    constant = (surface[:-2] == surface[1:-1]) & (surface[1:-1] == surface[2:])
    deep[1:-1] = constant & (points[1:-1, :, 2] < surface[1:-1] - 0.02)
    deep[:11] = False
    sustained = np.zeros_like(deep)
    sustained[1:-1] = deep[:-2] & deep[1:-1] & deep[2:]
    return deep.any(1), sustained.any(1)


def check_trace(path: Path, motions: Path, robot):
    """Reconstruct spheres from the recorded joint order and the original robot USD."""
    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    data = np.load(path)
    if not np.isclose(data["step_dt"], 1 / 30):
        raise ValueError("Expected 30 Hz control frames")
    names = data["joint_names"].tolist()
    columns = list(range(7)) + [7 + names.index(name) for name in CSV_JOINTS]
    frames = data["frames"]
    rows = []
    for i, task in enumerate(data["task_names"][data["eval_task"]]):
        clip, level, kind = task.split()
        if kind != "course":
            continue
        with open(motions / f"{clip}_{level}.json") as file:
            boxes = json.load(file)["boxes"]
        pose = frames[: data["length"][i], i][:, columns]
        if not len(pose) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid trace for {task} in {path}")
        deep, sustained = penetration(foot_positions(robot, pose), boxes)
        rows.append(
            {
                "task": str(task),
                "rung": int(data["rung"][i]),
                "finished": bool(data["success"][i]),
                "frames": len(pose),
                "deep_frames": int(deep.sum()),
                "sustained_centers": int(sustained.sum()),
                "first_sustained_center": int(sustained.argmax()) if sustained.any() else None,
            }
        )
    if not rows:
        raise ValueError(f"No course trajectories in {path}")
    return rows


if __name__ == "__main__":
    from pxr import Usd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="Write one record per layout and start for each input")
    args = parser.parse_args()
    robot = Usd.Stage.Open(str(args.robot))
    reports = {}
    for path in args.traces:
        reports[str(path)] = rows = check_trace(path, args.motions, robot)
        for label, group in (("all", rows), ("finished", [row for row in rows if row["finished"]])):
            if not group:
                continue
            flagged = sum(row["sustained_centers"] > 0 for row in group)
            count = sum(row["frames"] for row in group)
            deep = sum(row["deep_frames"] for row in group)
            print(f"{path.name} {label} sustained in {flagged}/{len(group)} traces, deep in {deep}/{count} frames")
    if args.out:
        args.out.write_text(json.dumps(reports, indent=2) + "\n")
