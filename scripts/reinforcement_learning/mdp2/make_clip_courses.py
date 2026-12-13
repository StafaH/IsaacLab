# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make one-box courses that keep a clip's own box and start: up the clip's way, then down the far side.

    make_clip_courses.py <motions folder> <out folder> <first course number> <clip numbers, as 22,23,5> [back]

For each clip and level, course ``number`` (counting up from the first) has the clip's boxes and three waypoints:
the clip's first frame on the floor, its first frame standing on top of the box (the pelvis within 5 cm of its
highest), and the first frame again moved to the far side of the box, mirrored through the box's centre along the
way from the start to the box. So the climb up is the clip's own, and only the way down the far side is new. With
``back``, the last waypoint is the start itself: up onto the box and down again on the side the clip came from. With
``clip``, the waypoints follow the clip itself: its start, its first frame on top, the middle of its stand on top,
and its last frame. With ``approach_train``, ``approach_test``, ``approach_random<count>`` or
``approach_test<count>``, the clip courses get a first waypoint on the floor away from the clip's start, standing at
another heading (angle from the start away from the box, distance, turn: a fixed set, or as many drawn at random,
with another seed for the test sets), so the course begins by walking to the clip's start. Writes into the out folder
in the format of make_long_courses.py; the folder must already hold the clips (link them first).
"""

import json
import os
import sys

import numpy as np

STRIDE = 5
LEVELS = ("0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2")

source, folder, first = sys.argv[1], sys.argv[2], int(sys.argv[3])
clips = [int(c) for c in sys.argv[4].split(",")]
mode = sys.argv[5] if len(sys.argv) > 5 else "far"
# Approach waypoints: (angle from the way out of the box [deg], distance [m], turn of the heading [deg]).
APPROACH = {
    "train": [
        (-105, 1.0, 150),
        (-75, 1.5, -90),
        (-45, 1.0, 60),
        (-15, 1.5, -150),
        (15, 1.0, 120),
        (45, 1.5, -45),
        (75, 1.0, 90),
        (105, 1.5, -120),
    ],
    "test": [(-90, 1.25, -60), (-30, 1.25, 170), (30, 1.25, -170), (90, 1.25, 60)],
}


def turned(pose, angle):
    """Return the root pose (x, y, z, quaternion x, y, z, w, ...) turned by ``angle`` [rad] about the vertical."""
    out = pose.copy()
    x, y, z, w = pose[3:7]
    s, c = np.sin(angle / 2.0), np.cos(angle / 2.0)
    out[3:7] = [c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z]
    return out


def write(number, waypoints, clip_data, slab, boxes, level):
    """Write course ``number`` at ``level``: each waypoint held for STRIDE frames."""
    poses = np.repeat(np.array(waypoints), STRIDE, axis=0)
    data = {"fps": clip_data["fps"], "frames": len(poses), "boxes": [*slab, *boxes]}
    data["course"] = {"first": STRIDE // 2, "stride": STRIDE, "waypoints": len(waypoints)}
    out = os.path.join(folder, f"climb_{number}_z{level}")
    np.savetxt(f"{out}.csv", poses, delimiter=",", fmt="%.6f")
    with open(f"{out}.json", "w") as file:
        json.dump(data, file, indent=1)


for index, clip in enumerate(clips):
    number = first + index
    for level in LEVELS:
        stem = os.path.join(source, f"climb_{clip:02d}_z{level}")
        if not os.path.exists(f"{stem}.csv"):
            continue
        rows = np.loadtxt(f"{stem}.csv", delimiter=",")
        with open(f"{stem}.json") as file:
            clip_data = json.load(file)
        boxes = [b for b in clip_data["boxes"] if max(b["size"][:2]) < 3.0]
        slab = [b for b in clip_data["boxes"] if max(b["size"][:2]) >= 3.0]
        top_box = max(boxes, key=lambda b: b["size"][2])
        start = rows[0].copy()
        top = rows[int(np.argmax(rows[:, 2] > rows[:, 2].max() - 0.05))].copy()
        far = start.copy()
        centre = np.array(top_box["centre"][:2])
        far[:2] = start[:2] if mode == "back" else 2.0 * centre - start[:2]
        waypoints = [start, top, far]
        if mode == "clip" or mode.startswith("approach"):
            # The middle of the clip's last stretch standing on the box, as the trainer starts its down tasks
            # (--down_start mid): high enough, upright, and slow.
            height = max(b["size"][2] for b in boxes)
            quat = rows[:, 3:7]
            up = 1.0 - 2.0 * (quat[:, 0] ** 2 + quat[:, 1] ** 2)
            speed = np.linalg.norm(np.gradient(rows[:, :3], 1.0 / clip_data["fps"], axis=0), axis=1)
            standing = (rows[:, 2] - rows[0, 2] > 0.8 * height - 0.12) & (up > 0.94) & (speed < 0.5)
            edges = np.diff(np.concatenate([[0], standing.astype(int), [0]]))
            begins, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
            middle = (begins[-1] + ends[-1]) // 2
            waypoints = [start, top, rows[middle].copy(), rows[-1].copy()]
        if mode.startswith("approach"):
            # One course per approach waypoint: ``approach_train`` or ``approach_test``.
            out_of_box = np.arctan2(*(start[:2] - centre)[::-1])
            kind = mode.split("_")[1]
            if kind == "audit":
                # Independent of the original training (0) and validation (1) draws.
                rng = np.random.default_rng(42)
                variants = [(rng.uniform(-110, 110), rng.uniform(0.8, 1.8), rng.uniform(-180, 180)) for _ in range(40)]
            elif kind in APPROACH:
                variants = APPROACH[kind]
            else:
                # ``approach_random32`` (or another count) draws that many: test sets use another seed.
                count = int(kind.removeprefix("random").removeprefix("test"))
                rng = np.random.default_rng(1 if kind.startswith("test") else 0)
                variants = [
                    (rng.uniform(-110, 110), rng.uniform(0.8, 1.8), rng.uniform(-180, 180)) for _ in range(count)
                ]
            for offset, (angle, distance, turn) in enumerate(variants):
                way = out_of_box + np.radians(angle)
                pose = turned(start, np.radians(turn))
                pose[:2] = start[:2] + distance * np.array([np.cos(way), np.sin(way)])
                write(number + offset, [pose, *waypoints], clip_data, slab, boxes, level)
            continue
        write(number, waypoints, clip_data, slab, boxes, level)
    print(f"climb_{number}: clip {clip}")
