# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terminations of the parkour task."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental import mdp2


@wp.func
def _after_steps(
    world: int, episode_length: wp.array(dtype=wp.int32), episode: wp.array2d(dtype=float), column: int
) -> bool:
    return float(episode_length[world]) >= episode[world, column]


after_steps = mdp2.Term(warp=_after_steps)
"""Whether the episode has run for the steps in ``column`` of the ``episode`` input."""


@wp.func
def _above_limit(world: int, value: wp.array(dtype=float), episode: wp.array2d(dtype=float), column: int) -> bool:
    return value[world] > episode[world, column]


above_limit = mdp2.Term(warp=_above_limit)
"""Whether the ``value`` input, one float per world, is above ``column`` of the ``episode`` input."""


@wp.func
def _left_tile(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    episode: wp.array2d(dtype=float),
    column: int,
    default: float,
) -> bool:
    offset = wp.transform_get_translation(root_link_pose_w[world]) - env_origins[world]
    distance = wp.where(episode[world, column] > 0.0, episode[world, column], default)
    return offset[0] * offset[0] + offset[1] * offset[1] > distance * distance


left_tile = mdp2.Term(warp=_left_tile)
"""Whether the root is farther from the origin of the tile in the ground plane than ``column`` of the ``episode``
input [m], or than ``default`` where that is zero."""


@wp.func
def _joint_speed_above(
    world: int, joint_vel: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32), limit: float
) -> bool:
    for k in range(joint_ids.shape[0]):
        speed = wp.abs(joint_vel[world, joint_ids[k]])
        if speed > limit or wp.isnan(speed):
            return True
    return False


joint_speed_above = mdp2.Term(warp=_joint_speed_above)
"""Whether a joint turns faster than ``limit`` [rad/s], or at a speed that is not a number: far beyond what a motor
can do, the simulation of the world diverged even where its values stay finite."""


@wp.func
def _contact_above_column(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    episode: wp.array2d(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    column: int,
    threshold: float,
    grace: int,
) -> bool:
    limit = threshold
    if column >= 0:
        limit = episode[world, column]
    if limit <= 0.0 or episode_length[world] <= grace:
        return False
    for k in range(body_ids.shape[0]):
        for step in range(net_normal_forces_w_history.shape[1]):
            if wp.length(net_normal_forces_w_history[world, step, body_ids[k]]) > limit:
                return True
    return False


contact_above_column = mdp2.Term(warp=_contact_above_column)
"""Whether a contact force on the ``body_ids`` bodies over the step exceeded ``column`` of the ``episode`` input, or
``threshold`` where ``column`` is negative [N]; never where that is zero, nor in the first ``grace`` steps of an
episode, which may hold the forces of the reset."""


@wp.func
def _end_effector_height_lost(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
    clip_body_pos: wp.array3d(dtype=float),
    start: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    end: wp.array(dtype=float),
    episode: wp.array2d(dtype=float),
    column: int,
) -> bool:
    limit = episode[world, column]
    if limit <= 0.0:
        return False
    frame = wp.min(int(start[world]) + episode_length[world], int(end[world]) - 1)
    for k in range(body_ids.shape[0]):
        b = body_ids[k]
        height = wp.transform_get_translation(body_link_pose_w[world, b])[2] - env_origins[world][2]
        if wp.abs(height - clip_body_pos[frame, b, 2]) > limit:
            return True
    return False


end_effector_height_lost = mdp2.Term(warp=_end_effector_height_lost)
"""Whether a body of ``body_ids`` (the hands and feet) is farther in height from the tracked frame than ``column``
of the ``episode`` input [m], as BeyondMimic ends tracking; never where that is zero."""
