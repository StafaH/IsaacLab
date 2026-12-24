# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Find standing windows and inspect the descent references used in the G1 parkour study.

Run this file with the motions directory and G1 USD from make_g1_rubber.py. The audit uses the
original 30 Hz poses and the lowest points of the foot collision spheres. It measures geometric
proximity, which cannot establish contact loads, dynamic feasibility, or safe landing.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def standing_windows(pose: torch.Tensor, top: float, dt: float) -> list[tuple[int, int]]:
    """Return half-open ranges of upright, slow frames near the platform, as used to split up and down tasks."""
    up = 1.0 - 2.0 * (pose[:, 3] ** 2 + pose[:, 4] ** 2)
    speed = torch.gradient(pose[:, :3], spacing=dt, dim=0)[0].norm(dim=-1)
    standing = (pose[:, 2] - pose[0, 2] > 0.8 * top - 0.12) & (up > 0.94) & (speed < 0.5)
    edges = torch.diff(standing.int(), prepend=standing.new_zeros(1).int(), append=standing.new_zeros(1).int())
    return list(zip(edges.eq(1).nonzero().flatten().tolist(), edges.eq(-1).nonzero().flatten().tolist(), strict=True))


def link_poses(robot, rows, names):
    """Compute world translation and rotation of named links from G1 CSV poses and authored joint frames."""
    from scipy.spatial.transform import Rotation

    from pxr import UsdPhysics

    from isaaclab_tasks.mdp2.tracking.mdp.events import CSV_JOINTS

    def rotation(quat):
        return Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])

    joints = {}
    for prim in robot.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            joints[joint.GetBody1Rel().GetTargets()[0]] = joint

    def transform(path):
        if path.name == "pelvis":
            return rows[:, :3], Rotation.from_quat(rows[:, 3:7])
        joint = joints[path]
        origin, parent = transform(joint.GetBody0Rel().GetTargets()[0])
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        angle = rows[:, 7 + CSV_JOINTS.index(joint.GetPrim().GetName())]
        motion = Rotation.from_rotvec(angle[:, None] * axis)
        child = (
            parent * rotation(joint.GetLocalRot0Attr().Get()) * motion * rotation(joint.GetLocalRot1Attr().Get()).inv()
        )
        position = origin + parent.apply(joint.GetLocalPos0Attr().Get()) - child.apply(joint.GetLocalPos1Attr().Get())
        return position, child

    return [transform(robot.GetDefaultPrim().GetChild(name).GetPath()) for name in names]


def foot_positions(robot, rows):
    """Transform each ankle's collision spheres into world coordinates using the authored joint frames."""
    from pxr import Usd, UsdGeom, UsdPhysics

    feet = []
    cache = UsdGeom.XformCache()
    names = ["left_ankle_roll_link", "right_ankle_roll_link"]
    for name, (position, orientation) in zip(names, link_poses(robot, rows, names), strict=True):
        foot = robot.GetDefaultPrim().GetChild(name)
        spheres = []
        for prim in Usd.PrimRange(foot, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Sphere) and prim.HasAPI(UsdPhysics.CollisionAPI):
                matrix, _ = cache.ComputeRelativeTransform(prim, foot)
                radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * np.linalg.norm(np.asarray(matrix)[0, :3])
                spheres.append(position + orientation.apply(matrix.ExtractTranslation()) - [0, 0, radius])
        if not spheres:
            raise ValueError(f"No foot collision spheres under {foot.GetPath()}")
        feet.append(np.stack(spheres, axis=1))
    return np.stack(feet, axis=1)


@dataclass(frozen=True)
class Descent:
    """Reference frames in the source CSV and estimated geometry of the first drop."""

    begin: int
    stop: int
    landing: int
    goal: int
    drop: float
    clearance: float
    start_angle: float
    end_angle: float


def measure_descent(robot, path: Path) -> Descent | None:
    """Measure foot clearance, the first lower support surface, and heading relative to the descent direction."""
    from scipy.spatial.transform import Rotation

    clip = json.loads(path.read_text())
    rows = np.loadtxt(path.with_suffix(".csv"), delimiter=",", dtype=np.float32)
    boxes = clip["boxes"]
    platform = max(boxes, key=lambda box: box["size"][2])
    top = platform["size"][2]
    windows = standing_windows(torch.from_numpy(rows), top, 1 / clip["fps"])
    if not windows or rows[-1, 2] - rows[0, 2] >= 0.2:
        return None
    begin, stop = max(windows, key=lambda span: span[1] - span[0])
    if stop - begin < round(0.2 * clip["fps"]):
        return None
    feet = foot_positions(robot, rows[begin:])
    surface = np.zeros(feet.shape[:-1])
    for box in boxes:
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        local = (feet[..., :2] - box["centre"][:2]) @ np.array([[c, -s], [s, c]])
        inside = (np.abs(local) <= np.array(box["size"][:2]) / 2).all(axis=-1)
        surface[inside] = np.maximum(surface[inside], box["size"][2])
    gap = feet[..., 2] - surface
    stance = np.where(surface == top, gap, np.inf)[: stop - begin].min(axis=(1, 2))
    # Proximity to a lower surface is an estimate of first touchdown, even if the other foot is still up.
    near = (np.abs(gap) <= 0.04) & (surface < top)
    if not near.any():
        return None
    hit = np.where(near)[0][0]
    lower = surface[hit][near[hit]].max()
    direction = rows[-1, :2] - rows[begin, :2]
    forward = Rotation.from_quat(rows[[begin, -1], 3:7]).apply([1, 0, 0])[:, :2]
    cosine = (forward @ direction) / (np.linalg.norm(forward, axis=1) * np.linalg.norm(direction))
    start, end = np.degrees(np.arccos(cosine.clip(-1, 1)))
    return Descent(begin, stop, begin + int(hit), len(rows) - 1, top - lower, np.median(stance), start, end)


def inspect_descent(robot, path: Path):
    """Print the measurements for a motion that includes a step down."""
    d = measure_descent(robot, path)
    if d is None:
        return
    print(
        f"{path.stem:18} {d.begin:5} {d.stop:5} {d.landing:5} {100 * d.drop:8.1f}"
        f" {100 * d.clearance:8.1f} {d.start_angle:9.1f} {d.end_angle:8.1f}"
    )


if __name__ == "__main__":
    from pxr import Usd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path)
    parser.add_argument("robot", type=Path)
    parser.add_argument("--level", default="0.8")
    args = parser.parse_args()
    robot = Usd.Stage.Open(str(args.robot))
    print("Clip               Start  Stop   Hit  Drop_cm   Gap_cm Start_deg  End_deg")
    for number in range(29):
        inspect_descent(robot, args.motions / f"climb_{number:02d}_z{args.level}.json")
