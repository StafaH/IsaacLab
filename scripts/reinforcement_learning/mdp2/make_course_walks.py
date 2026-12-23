# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Add level walking to the G1 tracking library, using the 30 Hz Unitree LAFAN1 retargeting.

Supply the G1 CSV directory described by the MDP2 tracking task and a prepared parkour
motion directory. Each walk is an unwarped window from one source recording. Only a
constant translation places the motion on the same floor as the flat training routes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

RECORDINGS = (
    "walk1_subject1",
    "walk1_subject2",
    "walk1_subject5",
    "walk2_subject1",
    "walk2_subject3",
    "walk2_subject4",
)


def walk_window(poses: np.ndarray) -> int:
    """Select the four seconds closest to a straight two-meter approach in the initial heading."""
    if poses.ndim != 2 or poses.shape[1] != 36 or len(poses) < 121 or not np.isfinite(poses).all():
        raise ValueError("Expected four seconds or more of finite 29-DoF G1 poses at 30 Hz")
    forward = Rotation.from_quat(poses[:, 3:7]).apply([1, 0, 0])[:, :2]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(min=1e-8)
    # Half a second at each end of the straight path favors starting and ending slowly.
    distance = 2 * np.clip((np.arange(121) / 30 - 0.5) / 3, 0, 1)
    xy = np.lib.stride_tricks.sliding_window_view(poses[:, :2], len(distance), axis=0)
    error = xy - xy[:, :, :1] - forward[: len(xy), :, None] * distance
    return int(np.argmin(np.mean(np.sum(error**2, axis=1), axis=1)))


def prepare(source: Path, motions: Path):
    """Take one forward window per recording and retain its source coordinates in the metadata."""
    (slab,) = json.loads((motions / "climb_16000_z0.8.json").read_text())["boxes"]
    floor = slab["centre"][2] + slab["size"][2] / 2
    for number, recording in enumerate(RECORDINGS, start=1300):
        poses = np.loadtxt(source / f"{recording}.csv", delimiter=",")
        first = walk_window(poses)
        rows = poses[first : first + 121].copy()
        rows[:, :3] += [-rows[0, 0], -rows[0, 1], floor]
        metadata = {
            "fps": 30.0,
            "frames": len(rows),
            "boxes": [slab],
            "walking": {"recording": recording, "first": first},
        }
        stem = f"climb_{number}_z0.8"
        np.savetxt(motions / f"{stem}.csv", rows, delimiter=",")
        (motions / f"{stem}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("motions", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.motions)
