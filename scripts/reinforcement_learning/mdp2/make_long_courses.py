# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make long obstacle courses, procedurally, as clips with waypoints (the format of make_courses.py).

    make_long_courses.py <folder with every level of the clips> <out folder> [tile size, 24] [sets] [maximum step in m]

The sets default to ``lines:60-69,towers:70-79``. A set is ``lines``, ``towers``, ``lines20`` (lines of twenty
boxes, as the long courses of HIL), ``lines1`` or ``lines2`` (short lines of one or two boxes), ``lines1near``
(one box 0.4 to 0.6 m ahead), or ``mixed`` (three crossings followed by a four-step tower), and a range
of course numbers. Reserve disjoint numbers for testing.

Use e.g. ``lines@0.25+800:60-62`` to generate routes 860-862 using the same horizontal paths, turns and
landing points as 60-62 with a quarter of their relief above the slab. A factor of zero removes the boxes.
Keep all variants of a given seed in the same split.
A maximum step caps each individual rise on unscaled layouts for matched height diagnostics.
For one-box diagnostics, use e.g. ``drop@0.45+100:8400-8423,drop@0.58+200:8400-8423``.
For drop the number after @ is the fixed step height above the slab in metres. For
``mixed_near@0.52+100:8200-8223``, it is the distance beyond each of the three box edges in
metres. Change the intermediate landing commands after placing the tower and centring the course.

Links every file of the first folder into the second, then adds, at the levels 0.6 to 1.2:

- ``climb_60`` to ``climb_69``, lines: five boxes in a row, as in the parkour courses of HIL (arXiv 2505.12619). The
  way turns by up to 20 degrees at each box, and the boxes are 2 to 3 m apart. The robot climbs onto each box and
  down on its far side.
- ``climb_70`` to ``climb_79``, towers: four boxes, each higher than the last by a step. The robot climbs from one box
  onto the next, which stands to the left of the current box, ahead of it, or to its right.

A level scales the steps as it scales the box of a clip: a step is 0.84 m times the level, less a random part of up
to two fifths of it, so no step exceeds the climbable limit of about 1.2 m. Every course of a number and a level
draws its own boxes from its own seed, so the courses that are held out of training differ from the trained ones.

The waypoints are standing poses of climb_26 at the course's level, turned and moved onto the course: its first
frame on the floor and on boxes where the robot turns, and its goal frame on top of a box after climbing. Between
two waypoints is one climb, up or down, or a walk.
"""

import json
import os
import sys

import numpy as np

STRIDE = 5
LEVELS = ("0.6", "0.7", "0.8", "0.9", "1.0", "1.1", "1.2")
STEP = 0.838  # The box of climb_26 at level 1.0 [m].
CELL = 2.0  # The top of a box of a tower [m].
SLAB = 0.074  # The floor slab of generated courses [m].
GOAL_FRAME = 147  # climb_26's goal frame, on its box.


def rotate(xy, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pose(row, xy, height, heading):
    """Return the row of a clip turned to ``heading`` and moved to ``xy``, standing on a surface at ``height``."""
    row = row.copy()
    turn = heading - yaw_of(row[3:7])
    # Turn about the vertical axis: the quaternion (x, y, z, w) of the turn times that of the row.
    c, s = np.cos(0.5 * turn), np.sin(0.5 * turn)
    x, y, z, w = row[3:7]
    row[3:7] = [c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z]
    row[:2] = xy
    row[2] = height + row[2]
    return row


def box(centre, size, height, yaw):
    return {"centre": [centre[0], centre[1], 0.5 * height], "size": [size[0], size[1], height], "yaw": yaw}


def centred(course):
    """Return the course moved so that the middle of its waypoints and boxes lies on the middle of the tile."""
    boxes, poses = course
    points = np.array([row[:2] for row in poses] + [b["centre"][:2] for b in boxes])
    shift = -0.5 * (points.min(0) + points.max(0))
    boxes = [{**b, "centre": [b["centre"][0] + shift[0], b["centre"][1] + shift[1], b["centre"][2]]} for b in boxes]
    poses = [np.concatenate([row[:2] + shift, row[2:]]) for row in poses]
    return boxes, poses


def fits(course, half):
    """Whether the course lies well on the tile: the corners of its boxes a metre from the tile's edge, and its
    waypoints 1.5 m inside the distance from the middle at which a world leaves the tile (``half`` less 0.3 m)."""
    boxes, poses = course
    for b in boxes:
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                corner = np.array(b["centre"][:2]) + rotate([sx * b["size"][0], sy * b["size"][1]], b["yaw"])
                if np.abs(corner).max() > half - 1.0:
                    return False
    return all(np.hypot(*row[:2]) <= half - 0.3 - 1.5 for row in poses)


def line(rng, level, floor, top, half, scale, count=5, near=(1.2, 2.0), fixed_step=None):
    """``count`` boxes in a row: onto each and down its far side, the way turning by up to 20 degrees at each. The
    near face of each box lies ``near`` [m] ahead of the pose before it."""
    heading = rng.uniform(-0.2, 0.2)
    at = rotate([-(half - 1.5), 0.0], heading)
    boxes, poses = [], [pose(floor, at, SLAB, heading)]
    for _ in range(count):
        heading += np.radians(rng.uniform(-20.0, 20.0))
        ahead = rotate([1.0, 0.0], heading)
        depth, width = rng.uniform(0.7, 2.4), rng.uniform(1.4, 2.2)
        height = STEP * float(level) * rng.uniform(0.6, 1.0)
        height = SLAB + (scale * (height - SLAB) if fixed_step is None else fixed_step)
        if max_step is not None:
            height = SLAB + min(max_step, height - SLAB)
        # The near face 1.2 to 2.0 m ahead, so that faces are 2 to 3 m apart with the landing in front of the last.
        face = at + rng.uniform(*near) * ahead
        boxes.append(box(face + 0.5 * depth * ahead, (depth, width), height, heading))
        poses.append(pose(top, face + 0.45 * ahead, height, heading))
        at = face + (depth + 0.9) * ahead
        poses.append(pose(floor, at, SLAB, heading))
    return boxes, poses


def tower(rng, level, floor, top, half, scale):
    """Four boxes on a grid, each a step higher than the last, beside it to the left, ahead or to the right."""
    direction = 0  # Quarter turns from +x.
    cells = [(0, 0)]
    for _ in range(3):
        turn = rng.choice([-1, 0, 1])
        step = rotate([1.0, 0.0], 0.5 * np.pi * (direction + turn)).round().astype(int)
        cell = (cells[-1][0] + step[0], cells[-1][1] + step[1])
        # The robot approaches the first box from the west. A U-turn can otherwise
        # place the last platform directly over the initial pose on the slab.
        if cell in cells or cell == (-1, 0):
            return None
        cells.append(cell)
        direction += turn
    centres = np.array(cells, float) * CELL
    centres -= 0.5 * (centres.min(0) + centres.max(0))
    heading = 0.0
    start = centres[0] - (0.5 * CELL + 1.4) * rotate([1.0, 0.0], heading)
    poses, boxes, height = [pose(floor, start, SLAB, heading)], [], 0.0
    surface = SLAB
    for k, centre in enumerate(centres):
        if k:
            way = centre - centres[k - 1]
            new = np.arctan2(way[1], way[0])
            if abs(np.angle(np.exp(1j * (new - heading)))) > 0.1:
                # Turn on the middle of the box below, facing the next.
                poses.append(pose(floor, centres[k - 1], surface, new))
            heading = new
        height += STEP * float(level) * rng.uniform(0.6, 1.0)
        previous = surface
        surface = SLAB + scale * (height - SLAB)
        if max_step is not None:
            surface = min(previous + max_step, surface)
            height = surface
        boxes.append(box(centre, (CELL, CELL), surface, 0.0))
        entry = centre - 0.5 * CELL * rotate([1.0, 0.0], heading)
        poses.append(pose(top, entry + 0.5 * rotate([1.0, 0.0], heading), surface, heading))
    return boxes, poses


def mixed(rng, level, floor, top, half, scale):
    """Join the final landing to the tower approach, with no extra waypoint or reset at the join."""
    boxes, poses = line(rng, level, floor, top, half, scale, count=3)
    ascent = tower(rng, level, floor, top, half, scale)
    if ascent is None:
        return None
    platforms, climb = ascent
    # Keep the tower entirely ahead of the approach so a late turn cannot block the line.
    if any(platform["centre"][0] < platforms[0]["centre"][0] for platform in platforms):
        return None
    landing = poses[-1][:2]
    heading = yaw_of(poses[-1][3:7])

    def place(xy):
        return landing + rotate(xy - climb[0][:2], heading)

    for platform in platforms:
        size = platform["size"]
        boxes.append(box(place(platform["centre"][:2]), size, size[2], heading))
    for row in climb[1:]:
        poses.append(pose(row, place(row[:2]), 0.0, heading + yaw_of(row[3:7])))
    return boxes, poses


def write(folder, number, level, fps, poses, boxes, tile):
    rows = np.repeat(np.array(poses), STRIDE, axis=0)
    slab = {"centre": [0.0, 0.0, 0.5 * SLAB], "size": [tile - 0.4, tile - 0.4, SLAB], "yaw": 0.0}
    data = {"fps": fps, "frames": len(rows), "boxes": [slab, *boxes]}
    data["course"] = {"first": STRIDE // 2, "stride": STRIDE, "waypoints": len(poses)}
    stem = os.path.join(folder, f"climb_{number}_z{level}")
    np.savetxt(f"{stem}.csv", rows, delimiter=",", fmt="%.6f")
    with open(f"{stem}.json", "w") as file:
        json.dump(data, file, indent=1)


source, folder = sys.argv[1], sys.argv[2]
tile = float(sys.argv[3]) if len(sys.argv) > 3 else 24.0
max_step = float(sys.argv[5]) if len(sys.argv) > 5 else None
if max_step is not None and not 0 < max_step < np.inf:
    raise ValueError("Expected a positive finite maximum step in metres")
sets = []
for part in (sys.argv[4] if len(sys.argv) > 4 else "lines:60-69,towers:70-79").split(","):
    kind, numbers = part.split(":")
    low, high = (int(n) for n in numbers.split("-"))
    kind, _, variant = kind.partition("@")
    scale, offset = 1.0, 0
    if variant:
        factor, shift = variant.split("+")
        scale, offset = float(factor), int(shift)
        if max_step is not None and scale != 1.0:
            raise ValueError("Use either a height factor or a maximum step")
        if not 0 <= scale <= 1 or offset <= 0:
            raise ValueError("Expected a height factor in [0, 1] and a positive course number offset")
    if kind == "drop" and (not variant or not scale or max_step is not None):
        raise ValueError("A drop requires a positive fixed step and no height cap")
    if kind == "mixed_near" and (not variant or not 0 < scale < 0.9 or max_step is not None):
        raise ValueError("Expected a landing distance between zero and 90 cm and no height cap")
    sets.append((kind, range(low + offset, high + offset + 1), scale, offset))
numbers_used = set()
for _, numbers, _, _ in sets:
    for number in numbers:
        if number in numbers_used:
            raise ValueError(f"Duplicate output course {number}")
        numbers_used.add(number)
        for level in LEVELS:
            for ext in ("json", "csv"):
                name = f"climb_{number}_z{level}.{ext}"
                if any(os.path.lexists(os.path.join(root, name)) for root in (source, folder)):
                    raise FileExistsError(name)
os.makedirs(folder, exist_ok=True)
for name in os.listdir(source):
    if not os.path.exists(os.path.join(folder, name)):
        os.symlink(os.path.realpath(os.path.join(source, name)), os.path.join(folder, name))
for level in LEVELS:
    with open(os.path.join(source, f"climb_26_z{level}.json")) as file:
        clip = json.load(file)
    rows = np.loadtxt(os.path.join(source, f"climb_26_z{level}.csv"), delimiter=",")
    lift = max(b["size"][2] for b in clip["boxes"] if b["size"][0] < 3.0)
    # The two standing poses, with the root height over the surface that they stand on.
    floor, top = rows[0].copy(), rows[GOAL_FRAME].copy()
    # The source slab scales with the clip. Subtracting the fixed course slab instead
    # puts the feet below the new surface on low levels, including at the initial reset.
    floor[2] -= max((b["size"][2] for b in clip["boxes"] if min(b["size"][:2]) >= 3.0), default=0.0)
    top[2] -= lift
    for kind, numbers, scale, offset in sets:
        for number in numbers:
            rng = np.random.default_rng([number - offset, int(round(10 * float(level)))])
            make = {
                "lines": line,
                "towers": tower,
                "mixed": mixed,
                "mixed_near": mixed,
                "lines20": lambda *a: line(*a, count=20),
                "lines1": lambda *a: line(*a, count=1),
                "drop": lambda *a: line(*a, count=1, fixed_step=a[-1]),
                "lines2": lambda *a: line(*a, count=2),
                "lines1near": lambda *a: line(*a, count=1, near=(0.4, 0.6)),
            }[kind]
            for _ in range(100000):
                course = make(rng, level, floor, top, 0.5 * tile, 1.0 if kind == "mixed_near" else scale)
                if course is not None and fits(course := centred(course), 0.5 * tile):
                    break
            else:
                raise RuntimeError(f"climb_{number} z{level}: no {kind} course fits the tile")
            boxes, poses = course
            if kind == "mixed_near":
                # Moving these waypoints before fitting could move the tower or change the sample.
                for i, obstacle in enumerate(boxes[:3], start=1):
                    forward = rotate([1.0, 0.0], obstacle["yaw"])
                    edge = obstacle["centre"][:2] + 0.5 * obstacle["size"][0] * forward
                    if not np.allclose(poses[2 * i][:2], edge + 0.9 * forward, atol=1e-6, rtol=0):
                        raise ValueError("Expected the original 90 cm landing commands")
                    poses[2 * i][:2] = edge + scale * forward
            write(folder, number, level, clip["fps"], poses, boxes if scale else [], tile)
print(folder, ", ".join(f"{kind} climb_{n[0]}-{n[-1]}" for kind, n, _, _ in sets), "levels", LEVELS)
