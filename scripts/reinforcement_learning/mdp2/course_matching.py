# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Match training courses and goal-world movement to recorded demonstrations."""

import json
from pathlib import Path

import numpy as np
import torch
from course_transfer import tournament

from isaaclab.utils.math import quat_apply_inverse


def pelvis_motion(pose, velocity, horizon: float):
    """Compare upright direction and twist in pelvis coordinates so clips can face any course heading."""
    # Express translation over the horizon in units of half the G1's standing pelvis height.
    # Scale by two since a pelvis rotation affects both legs and both arms together.
    quat = pose[:, 3:7]
    up = torch.zeros_like(velocity[:, :3])
    up[:, 2] = 1
    local = quat_apply_inverse(quat[:, None], torch.stack((up, velocity[:, :3], velocity[:, 3:]), dim=1))
    return 2 * torch.cat((local[:, 0], (horizon / 0.4) * local[:, 1], horizon * local[:, 2]), dim=1)


def g1_posture(joints, pelvis):
    """Joint angles and gravity alignment of both trunk links in G1 CSV order.

    The pelvis feature starts with twice the local world-up vector. Rotate that vector into
    the torso frame by the inverse of the G1 waist chain (yaw Z, roll X, pitch Y). Using
    both vectors captures compounded lean even when individual joint angles are plausible.
    """
    up = pelvis[:, :3] * 0.5
    x, y, z = up.unbind(1)
    waist = joints[:, 12:15]
    cy, cr, cp = waist.cos().unbind(1)
    sy, sr, sp = waist.sin().unbind(1)
    x, y = cy * x + sy * y, cy * y - sy * x
    y, z = cr * y + sr * z, cr * z - sr * y
    torso = torch.stack((cp * x - sp * z, y, sp * x + cp * z), dim=1)
    return torch.cat((joints, up, torso), dim=1)


class MotionSupport:
    """Distance to a single demonstrated pose and its simultaneous velocity, independent of clip phase."""

    def __init__(self, tasks, joint_pos, joint_vel, horizon: float, pelvis=None, envelope=False):
        # The caller supplies only eligible tracking tasks. Up and down windows may overlap.
        windows = [torch.arange(begin, end, device=joint_pos.device) for _, begin, _, end in tasks.tolist()]
        if not windows:
            raise ValueError("Motion matching requires a training clip")
        frames = torch.cat(windows).unique()
        self.horizon = horizon
        reference = torch.cat((joint_pos[frames], horizon * joint_vel[frames]), dim=1)
        if pelvis is not None:
            reference = torch.cat((reference, pelvis[frames]), dim=1)
        self.reference = reference.T.contiguous()
        self.bias = reference.square().sum(1)
        self.envelope = envelope
        if envelope:
            if pelvis is None or joint_pos.shape[1] != 29:
                raise ValueError("The posture envelope requires G1 joints and pelvis motion")
            posture = g1_posture(joint_pos[frames], pelvis[frames])
            self.lower, self.upper = torch.aminmax(posture, dim=0)

    def error(self, joint_pos, joint_vel, valid, pelvis=None):
        """Mean squared tracking error plus the optional worst excursion outside demonstrated ranges."""
        state = torch.cat((joint_pos, self.horizon * joint_vel), dim=1)
        if pelvis is not None:
            state = torch.cat((state, pelvis), dim=1)
        # Expand the squared distance to avoid materializing worlds x frames x joints.
        nearest = torch.addmm(self.bias, state, self.reference, alpha=-2).amin(dim=1)
        error = (state.square().sum(1) + nearest).clamp_min(0) / joint_pos.shape[1]
        if self.envelope:
            posture = g1_posture(joint_pos, pelvis)
            # A single extreme bend should not be diluted across 29 joints. Inside the
            # training envelope the original nearest-frame objective is unchanged.
            outside = posture - torch.clamp(posture, min=self.lower, max=self.upper)
            error = error + outside.square().amax(dim=1)
        return torch.where(valid, error, 0.0)


def steps_between_surfaces(layout: dict, waypoints: np.ndarray) -> np.ndarray:
    """Signed step at each target, independent of changes in the standing pose or heading."""
    surface = np.zeros(len(waypoints))
    for box in layout["boxes"]:
        center, size = np.array(box["centre"]), np.array(box["size"])
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        local = (waypoints[:, :2] - center[:2]) @ np.array([[c, -s], [s, c]])
        inside = (np.abs(local) <= size[:2] / 2).all(axis=1)
        surface[inside] = np.maximum(surface[inside], center[2] + size[2] / 2)
    return np.diff(surface)


def clip_step(layout: dict, direction: str) -> float:
    """Represent an up or down task by its largest single step above the supporting slab."""
    if direction == "walk" and "walking" in layout:
        return 0.0
    heights = [box["size"] for box in layout["boxes"]]
    slab = max((z for x, y, z in heights if min(x, y) >= 3.0), default=0.0)
    platforms = sorted(z for x, y, z in heights if min(x, y) < 3.0)
    if not platforms or platforms[0] <= slab or direction not in ("up", "down"):
        raise ValueError("Expected an ascent or descent with at least one step above the floor")
    height = max(np.diff([slab, *platforms]))
    return float(height if direction == "up" else -height)


class HeightMatching:
    """Draw a failed leg, then prefer the closer of two uniform demonstrations.

    Signed height similarity is one minus the absolute difference divided by the sum of
    magnitudes. Opposite directions tie at zero. Two flat steps match exactly.
    Precompute the exact tournament probability for every training leg, including ties.
    The tracker gets the average of those distributions over the last interval of failures.
    """

    def __init__(self, steps: torch.Tensor, clips: torch.Tensor, tracking: torch.Tensor):
        self.ids = tracking.nonzero().flatten()
        if not self.ids.numel():
            raise ValueError("Height matching requires at least one tracking task")
        reference = clips[self.ids]
        query = steps.flatten()[:, None]
        magnitude = query.abs() + reference.abs()
        scores = 1 - (query - reference).abs() / torch.where(magnitude == 0, 1.0, magnitude)
        self.votes = tournament(scores, torch.ones_like(scores, dtype=torch.bool))
        self.failures = torch.zeros_like(steps)
        self.steps = steps
        self.clips = clips

    @classmethod
    def from_layouts(cls, folder, names, stages, tracking, max_legs):
        """Read only the training courses on the ladder and eligible motion tasks."""
        steps = np.zeros((len(names), max_legs), dtype=np.float32)
        clips = np.zeros(len(names), dtype=np.float32)
        for i in stages.unique().tolist() + tracking.nonzero().flatten().tolist():
            clip, level, kind = names[i].split()
            stem = Path(folder) / f"{clip}_{level}"
            layout = json.loads(Path(f"{stem}.json").read_text())
            if kind == "course":
                course = layout["course"]
                poses = np.loadtxt(f"{stem}.csv", delimiter=",", usecols=(0, 1))
                waypoints = poses[course["first"] :: course["stride"]][: course["waypoints"]]
                steps[i, : course["waypoints"] - 1] = steps_between_surfaces(layout, waypoints)
            else:
                clips[i] = clip_step(layout, kind)
        return cls(
            torch.as_tensor(steps, device=tracking.device), torch.as_tensor(clips, device=tracking.device), tracking
        )

    def record(self, tasks, reached, lost):
        """Charge each failed full start once to its next target, including the last goal hold."""
        index = tasks * self.failures.shape[1] + reached.long()
        self.failures.view(-1).index_add_(0, index, lost.float())

    def read(self, *, fixed_walk: bool = False):
        """Clear this interval and return reset probabilities in task order.

        The static control keeps the distribution for a failed flat step even after
        the learner reaches obstacles. Only the adaptive rule needs observed losses.
        """
        weights = torch.zeros_like(self.clips)
        if fixed_walk:
            scores = (self.clips[self.ids] == 0).float()[None]
            weights[self.ids] = tournament(scores, torch.ones_like(scores, dtype=torch.bool))[0]
        else:
            votes = self.failures.flatten() @ self.votes
            total = self.failures.sum()
            weights[self.ids] = torch.where(total > 0, votes / total.clamp_min(1), 1.0 / self.ids.numel())
        self.failures.zero_()
        return weights
