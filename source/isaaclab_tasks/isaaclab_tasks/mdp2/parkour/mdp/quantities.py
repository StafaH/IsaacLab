# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Quantities of the parkour task."""

from __future__ import annotations

import torch
import warp as wp
from isaaclab_experimental import mdp2


@wp.func
def _goal(
    world: int,
    element: int,
    clip_root_pose: wp.array2d(dtype=float),
    env_origins: wp.array(dtype=wp.vec3f),
    start: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    episode: wp.array2d(dtype=float),
    stage: wp.array(dtype=float),
) -> float:
    ahead = int(start[world]) + episode_length[world] + int(episode[world, 3])
    stride = int(episode[world, 11])
    if stride > 0:
        ahead = int(episode[world, 0]) + stride * (int(stage[world]) + 1)
    frame = wp.min(ahead, int(episode[world, 2]))
    if element < 3:
        return clip_root_pose[frame, element] + env_origins[world][element]
    rotation = wp.quatf(
        clip_root_pose[frame, 3], clip_root_pose[frame, 4], clip_root_pose[frame, 5], clip_root_pose[frame, 6]
    )
    forward = wp.quat_rotate(rotation, wp.vec3f(1.0, 0.0, 0.0))
    return wp.atan2(forward[1], forward[0])


goal = mdp2.Term(warp=_goal, shape=("worlds", 4))
"""The position [m] and heading [rad] of the clip's root at the goal frame of the episode, or at the frame that runs
ahead of the tracked one, whichever comes first. On a course, the frame is the next waypoint after the ``stage``
waypoints that the world has reached, see :data:`course`."""


def _course(
    episode: torch.Tensor,
    clip_root_pose: torch.Tensor,
    env_origins: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    stage: torch.Tensor,
    advanced: torch.Tensor,
    episode_length: torch.Tensor,
    *,
    radius: float,
    height_tolerance: float,
) -> torch.Tensor:
    # The waypoint that a world on a course heads for: the frame a stride per waypoint reached after its start.
    stride = episode[:, 11].long()
    goal = episode[:, 2].long()
    frame = torch.minimum(episode[:, 0].long() + stride * (stage.long() + 1), goal)
    offset = clip_root_pose[frame, :3] + env_origins - root_link_pose_w[:, :3]
    near = (offset[:, :2].norm(dim=-1) < radius) & (offset[:, 2].abs() < height_tolerance)
    advanced.copy_(((stride > 0) & (frame < goal) & near).float())
    stage.add_(advanced)
    # A course with a limit per waypoint gives a world that reaches one the time of the next.
    deadline = (advanced > 0.0) & (episode[:, 12] > 0.0)
    episode[:, 7] = torch.where(deadline, episode_length.float() + episode[:, 12], episode[:, 7])
    return stage.clone()


course = mdp2.Term(torch=_course, state={"stage": mdp2.State(), "advanced": mdp2.State()})
"""The waypoints of a course that the world has reached in its episode. A world reaches a waypoint, other than the
last, when its root is within ``radius`` [m] of the waypoint's root in the ground plane and ``height_tolerance`` [m]
of its height; its state ``advanced`` is one on that step. On a course with steps per waypoint in column 12 of the
episode, reaching one moves the end of the episode to that many steps later. Like ``mdp.sequence``, it keeps its
progress as state."""


@wp.func
def _at_goal(
    world: int,
    goal: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    episode: wp.array2d(dtype=float),
    height_tolerance: float,
    min_upright: float,
) -> float:
    pose = root_link_pose_w[world]
    offset = wp.vec3f(goal[world, 0], goal[world, 1], goal[world, 2]) - wp.transform_get_translation(pose)
    radius = episode[world, 5]
    up = wp.quat_rotate(wp.transform_get_rotation(pose), wp.vec3f(0.0, 0.0, 1.0))
    near = offset[0] * offset[0] + offset[1] * offset[1] < radius * radius
    if near and wp.abs(offset[2]) < height_tolerance and up[2] > min_upright:
        return 1.0
    return 0.0


at_goal = mdp2.Term(warp=_at_goal)
"""One if the root is upright within the episode's distance of the goal and ``height_tolerance`` [m] of its height."""
