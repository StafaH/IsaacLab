# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Create one-leg climbing tasks with a walking approach for the joint tracking experiment.

Use the training library prepared by make_course_walks.py. The two endpoints define a goal task, never a
tracking reference. The short walking window around the reset supplies the incoming velocity and gait phase.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

LEVELS = ("0.7", "0.8", "0.9", "1.0")
FLOOR = 0.074
STRIDE = 5


def arrival_frame(walk, speed):
    """Choose an actual forward stride near the desired speed, using the local pelvis heading."""
    heading = Rotation.from_quat(walk[2:-2, 3:7]).apply([1, 0, 0])[:, :2]
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-8)
    velocity = (walk[3:-1, :2] - walk[1:-3, :2]) * 15.0
    error = np.linalg.norm(velocity - speed * heading, axis=1)
    forward = (velocity * heading).sum(axis=1) > 0
    if not forward.any():
        raise ValueError("No forward walking stride in this recording")
    return 2 + np.argmin(np.where(forward, error, np.inf))


def approach_window(walk, frame, distance):
    """Place the middle sample on the approach axis facing the obstacle. Rotate all five poses together."""
    poses = walk[frame - 2 : frame + 3].copy()
    if poses.shape != (STRIDE, 36) or not np.isfinite(poses).all() or distance <= 0:
        raise ValueError("Expected five finite 29-DoF poses and a positive approach distance")
    rotations = Rotation.from_quat(poses[:, 3:7])
    forward = rotations[2].apply([1, 0, 0])
    turn = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    poses[:, :2] -= poses[2, :2].copy()
    poses[:, :3] = turn.apply(poses[:, :3])
    poses[:, 0] -= distance
    poses[:, 3:7] = (turn * rotations).as_quat()
    return poses


def ledge_task(approach, standing, rise, depth, width):
    """Build a forward landing with the same 45 cm inset as the horizontal courses."""
    if not (rise > 0 and depth > 0.45 and width > 0):
        raise ValueError("Expected a positive rise and a platform containing the target")
    goal = standing.copy()
    goal[:3] = [0.45, 0.0, FLOOR + rise + standing[2]]
    forward = Rotation.from_quat(goal[3:7]).apply([1, 0, 0])
    turn = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    goal[3:7] = (turn * Rotation.from_quat(goal[3:7])).as_quat()
    rows = np.concatenate((approach, np.tile(goal, (STRIDE, 1))))
    boxes = [
        {"centre": [0.0, 0.0, FLOOR / 2], "size": [23.6, 23.6, FLOOR], "yaw": 0.0},
        {"centre": [depth / 2, 0.0, (FLOOR + rise) / 2], "size": [depth, width, FLOOR + rise], "yaw": 0.0},
    ]
    course = {"first": STRIDE // 2, "stride": STRIDE, "waypoints": 2}
    return rows, {"fps": 30.0, "frames": len(rows), "boxes": boxes, "course": course}


def approach_face(layout, start_xy):
    """Identify a single-box approach from the initial root position without conditioning on hand placement."""
    (box,) = [item for item in layout["boxes"] if min(item["size"][:2]) < 3.0]
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    axes = np.array([[c, -s], [s, c]])
    local = (np.asarray(start_xy) - box["centre"][:2]) @ axes
    outside = np.abs(local) > np.array(box["size"][:2]) / 2
    if outside.sum() != 1:
        raise ValueError("Expected a start opposite a single face")
    axis = int(outside.argmax())
    return box, axis, -np.sign(local[axis]) * axes[:, axis]


def extend_platform(layout, start_xy, depth):
    """Extend only the far face of a single box, retaining the original hand placement and approach."""
    result = copy.deepcopy(layout)
    box, axis, normal = approach_face(result, start_xy)
    extension = depth - box["size"][axis]
    if extension < 0:
        raise ValueError("The new platform cannot be shorter than the source")
    delta = 0.5 * extension * normal
    box["centre"][:2] = (np.array(box["centre"][:2]) + delta).tolist()
    box["size"][axis] = depth
    return result


def prepare(source: Path, folder: Path, variant="arrivals"):
    """Prepare moving goal starts or matched depth interventions on the two original motion clips."""
    folder.mkdir(parents=True, exist_ok=True)
    # The default G1 configuration indexes the base library at import time.
    for path in source.glob("climb_*_z*"):
        if path.suffix in (".csv", ".json") and int(path.name.split("_")[1]) < 100:
            target = folder / path.name
            if target.is_symlink() and target.resolve() == path.resolve():
                continue
            target.symlink_to(path.resolve(strict=True))
    for level in LEVELS:
        if variant in ("shallow", "depth"):
            # Both arms duplicate each training task, so the sampler sees identical IDs and probabilities.
            # Only depth changes. Use the original reference frames for both surfaces.
            for clip in (22, 23):
                stem = f"climb_{clip}_z{level}"
                duplicate = f"climb_{2200 + clip}_z{level}"
                data = json.loads((source / f"{stem}.json").read_text())
                if variant == "depth":
                    xy = np.loadtxt(source / f"{stem}.csv", delimiter=",", max_rows=1)[:2]
                    data = extend_platform(data, xy, 2.4)
                (folder / f"{duplicate}.csv").write_bytes((source / f"{stem}.csv").read_bytes())
                (folder / f"{duplicate}.json").write_text(json.dumps(data, indent=2) + "\n")
            continue
        metadata = json.loads((source / f"climb_22_z{level}.json").read_text())
        tops = [box["size"][2] for box in metadata["boxes"]]
        rise = max(tops) - min(tops)
        # Match the top waypoint template of make_long_courses.py without loading any evaluation routes.
        top = np.loadtxt(source / f"climb_26_z{level}.csv", delimiter=",")[147]
        layout = json.loads((source / f"climb_26_z{level}.json").read_text())
        top[2] -= max(box["size"][2] for box in layout["boxes"])
        for index, depth in enumerate((0.8, 1.2, 1.8, 2.4)):
            walk = np.loadtxt(source / f"climb_{1300 + index}_z0.8.csv", delimiter=",")
            speed = (0.75, 0.45, 1.15, 0.6)[index]
            arrival = approach_window(walk, arrival_frame(walk, speed), 1.25)
            rows, data = ledge_task(arrival, top, rise, depth, 1.8)
            stem = f"climb_{2200 + index}_z{level}"
            np.savetxt(folder / f"{stem}.csv", rows, delimiter=",", fmt="%.7f")
            (folder / f"{stem}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--variant", choices=("arrivals", "shallow", "depth"), default="arrivals")
    args = parser.parse_args()
    prepare(args.source, args.folder, args.variant)
