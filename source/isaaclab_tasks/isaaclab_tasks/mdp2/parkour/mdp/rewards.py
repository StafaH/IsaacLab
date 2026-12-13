# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Rewards of the parkour task."""

from __future__ import annotations

import warp as wp
from isaaclab_experimental import mdp2


@wp.func
def _goal_reached(
    world: int,
    at_goal: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    episode: wp.array2d(dtype=float),
    stage: wp.array(dtype=float),
) -> float:
    stride = int(episode[world, 11])
    if stride > 0 and int(episode[world, 0]) + stride * (int(stage[world]) + 1) < int(episode[world, 2]):
        return 0.0
    if float(episode_length[world]) >= episode[world, 7]:
        return at_goal[world]
    return 0.0


goal_reached = mdp2.Term(warp=_goal_reached)
"""One on the last step of an episode whose root is at the goal, past every waypoint of a course."""


@wp.func
def _waypoint_reached(world: int, advanced: wp.array(dtype=float)) -> float:
    return advanced[world]


waypoint_reached = mdp2.Term(warp=_waypoint_reached)
"""One on the step that a world on a course reaches a waypoint, bound to the ``advanced`` state of the course."""


@wp.func
def _failed(
    world: int,
    terminated: wp.array(dtype=wp.bool),
    episode_length: wp.array(dtype=wp.int32),
    episode: wp.array2d(dtype=float),
) -> float:
    if terminated[world] and float(episode_length[world]) < episode[world, 7]:
        return 1.0
    return 0.0


failed = mdp2.Term(warp=_failed)
"""One on the step that ends an episode before its time, bound to ``mdp2.terminated``."""


@wp.func
def _joint_power_l1(
    world: int,
    applied_effort: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    total = float(0.0)
    for k in range(joint_ids.shape[0]):
        total += wp.abs(applied_effort[world, joint_ids[k]] * joint_vel[world, joint_ids[k]])
    return total


joint_power_l1 = mdp2.Term(warp=_joint_power_l1)
"""Sum of the mechanical power of the joints, as magnitudes [W]."""


@wp.func
def _contact_excess(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
) -> float:
    total = float(0.0)
    for k in range(body_ids.shape[0]):
        peak = float(0.0)
        for step in range(net_normal_forces_w_history.shape[1]):
            peak = wp.max(peak, wp.length(net_normal_forces_w_history[world, step, body_ids[k]]))
        total += wp.max(peak - threshold, 0.0)
    return total


contact_excess = mdp2.Term(warp=_contact_excess)
"""Sum over the ``body_ids`` bodies of how far their largest contact force over the step exceeds ``threshold`` [N]."""


@wp.func
def _contact_exp(
    world: int,
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
    threshold: float,
    rate: float,
    cap: float,
) -> float:
    total = float(0.0)
    for k in range(body_ids.shape[0]):
        peak = float(0.0)
        for step in range(net_normal_forces_w_history.shape[1]):
            peak = wp.max(peak, wp.length(net_normal_forces_w_history[world, step, body_ids[k]]))
        total += wp.min(wp.exp(rate * wp.max(peak - threshold, 0.0)) - 1.0, cap)
    return total


contact_exp = mdp2.Term(warp=_contact_exp)
"""Sum over the ``body_ids`` bodies of exp(``rate`` x the force over ``threshold``) - 1, each at most ``cap``: APEX's
penalty on hard contacts."""


@wp.func
def _hand_contact(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    net_normal_forces_w_history: wp.array3d(dtype=wp.vec3f),
    sensor_ids: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
    clip_body_pos: wp.array3d(dtype=float),
    clip_hand_contact: wp.array2d(dtype=float),
    start: wp.array(dtype=float),
    episode_length: wp.array(dtype=wp.int32),
    end: wp.array(dtype=float),
    sigma: float,
    force: float,
) -> float:
    frame = wp.min(int(start[world]) + episode_length[world], int(end[world]) - 1)
    total = float(0.0)
    for k in range(body_ids.shape[0]):
        if clip_hand_contact[frame, k] > 0.5:
            b = body_ids[k]
            target = wp.vec3f(clip_body_pos[frame, b, 0], clip_body_pos[frame, b, 1], clip_body_pos[frame, b, 2])
            position = wp.transform_get_translation(body_link_pose_w[world, b]) - env_origins[world]
            peak = float(0.0)
            for step in range(net_normal_forces_w_history.shape[1]):
                peak = wp.max(peak, wp.length(net_normal_forces_w_history[world, step, sensor_ids[k]]))
            total += 0.5 * wp.exp(-wp.length(position - target) / sigma) + 0.5 * wp.min(peak / force, 1.0)
    return total


hand_contact = mdp2.Term(warp=_hand_contact)
"""HDMI's contact reward for the hands: in frames where the tracked clip has a hand on a box (``clip_hand_contact``,
one column per hand), half for the hand near the clip's (exp of the distance over ``sigma``) and half for pressing on
it, up to ``force`` [N]."""
