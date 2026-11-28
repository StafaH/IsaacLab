# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the Allegro hand reorientation task, the MDP2 counterparts of :mod:`isaaclab_tasks.core.reorient.mdp`.

Poses are ``wp.transformf`` with ``(x, y, z, w)`` quaternions. The goal command is ``(x, y, z, qx, qy, qz, qw)``: the
position relative to the environment origin, and the orientation in the world frame.
"""

from __future__ import annotations

import math

import torch
import warp as wp
from isaaclab_experimental.mdp2 import Implementation, State, Term, uniform

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.math import quat_error_magnitude

# Random orientations.


@wp.func
def _random_quat(rng: wp.int32, offset: int) -> wp.quatf:
    """Return an orientation drawn uniformly from SO(3), from three draws starting at ``offset`` (Shoemake's method)."""
    u1 = wp.randf(wp.rand_init(rng, offset))
    u2 = wp.randf(wp.rand_init(rng, offset + 1))
    u3 = wp.randf(wp.rand_init(rng, offset + 2))
    a, b = wp.sqrt(1.0 - u1), wp.sqrt(u1)
    angle2, angle3 = 2.0 * wp.pi * u2, 2.0 * wp.pi * u3
    return wp.quatf(a * wp.sin(angle2), a * wp.cos(angle2), b * wp.sin(angle3), b * wp.cos(angle3))


def _random_quat_torch(rng: torch.Tensor, offset: int) -> torch.Tensor:
    u1, u2, u3 = (uniform(rng, 0.0, 1.0, offset=offset + k) for k in range(3))
    a, b = (1.0 - u1).sqrt(), u1.sqrt()
    angle2, angle3 = 2.0 * math.pi * u2, 2.0 * math.pi * u3
    return torch.stack([a * angle2.sin(), a * angle2.cos(), b * angle3.sin(), b * angle3.cos()], dim=-1)


# Actions.


@wp.func
def _joint_position_to_limits(
    world: int,
    action: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
):
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        limits = soft_joint_pos_limits[world, j]
        fraction = 0.5 * (wp.clamp(action[world, k], -1.0, 1.0) + 1.0)
        joint_pos_target[world, j] = fraction * (limits[1] - limits[0]) + limits[0]


def _joint_position_to_limits_torch(
    action: torch.Tensor,
    joint_pos_target: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    mask: torch.Tensor | None,
) -> None:
    limits = soft_joint_pos_limits[:, joint_ids]
    target = math_utils.unscale_transform(action.clamp(-1.0, 1.0), limits[..., 0], limits[..., 1])
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = target


joint_position_to_limits = Term(
    torch=_joint_position_to_limits_torch, warp=_joint_position_to_limits, shape=("worlds", "joint_ids")
)
"""Joint position targets that map actions in ``[-1, 1]`` onto the soft joint limits, clipping actions beyond them.

MDP1's ``EMAJointPositionToLimitsAction`` with ``alpha=1.0`` and ``rescale_to_limits=True``. Bind
``joint_pos_target`` as an output.
"""


# Errors to the goal.


@wp.func
def _orientation_error(
    world: int, command: wp.array2d(dtype=float), object_pose_w: wp.array(dtype=wp.transformf)
) -> float:
    goal = wp.quatf(command[world, 3], command[world, 4], command[world, 5], command[world, 6])
    return quat_error_magnitude(wp.transform_get_rotation(object_pose_w[world]), goal)


def _orientation_error_torch(command: torch.Tensor, object_pose_w: torch.Tensor) -> torch.Tensor:
    return math_utils.quat_error_magnitude(object_pose_w[:, 3:7], command[:, 3:7])


orientation_error = Term(torch=_orientation_error_torch, warp=_orientation_error)
"""Angle [rad] between the orientations of the object and the goal."""


@wp.func
def _position_error(
    world: int,
    command: wp.array2d(dtype=float),
    object_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
) -> float:
    goal = wp.vec3f(command[world, 0], command[world, 1], command[world, 2])
    return wp.length(wp.transform_get_translation(object_pose_w[world]) - env_origins[world] - goal)


position_error = Term(
    torch=lambda command, object_pose_w, env_origins: (object_pose_w[:, :3] - env_origins - command[:, :3]).norm(
        dim=-1
    ),
    warp=_position_error,
)
"""Distance [m] from the object to the goal position."""


# Goal command.


@wp.func
def _write_goal_quat(world: int, command: wp.array2d(dtype=float), rng: wp.int32):
    quat = _random_quat(rng, 0)
    for k in range(4):
        command[world, 3 + k] = quat[k]


@wp.func
def _reorient_command(
    world: int,
    command: wp.array2d(dtype=float),
    default_root_pose: wp.array(dtype=wp.transformf),
    goals: wp.array(dtype=float),
    init_pos_offset: wp.vec3f,
    rng: wp.int32,
):
    position = wp.transform_get_translation(default_root_pose[world]) + init_pos_offset
    for axis in range(3):
        command[world, axis] = position[axis]
    _write_goal_quat(world, command, rng)
    goals[world] = 0.0


@wp.func
def _resample_on_success(
    world: int,
    command: wp.array2d(dtype=float),
    object_pose_w: wp.array(dtype=wp.transformf),
    goals: wp.array(dtype=float),
    success_threshold: float,
    rng: wp.int32,
):
    if _orientation_error(world, command, object_pose_w) < success_threshold:
        goals[world] = goals[world] + 1.0
        _write_goal_quat(world, command, rng)


def _reorient_command_torch(
    mask: torch.Tensor,
    command: torch.Tensor,
    default_root_pose: torch.Tensor,
    goals: torch.Tensor,
    rng: torch.Tensor,
    *,
    init_pos_offset: tuple[float, float, float],
) -> None:
    # Offsets from host floats: a host copy cannot be captured in a CUDA graph.
    position = [default_root_pose[:, axis] + offset for axis, offset in enumerate(init_pos_offset)]
    goal = torch.cat([torch.stack(position, dim=-1), _random_quat_torch(rng, 0)], dim=-1)
    command.copy_(torch.where(mask[:, None], goal, command))
    goals.masked_fill_(mask, 0.0)


def _resample_on_success_torch(
    command: torch.Tensor,
    object_pose_w: torch.Tensor,
    goals: torch.Tensor,
    rng: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    success_threshold: float,
) -> None:
    reached = _orientation_error_torch(command, object_pose_w) < success_threshold
    if mask is not None:
        reached &= mask
    goals.add_(reached.float())
    command[:, 3:7] = torch.where(reached[:, None], _random_quat_torch(rng, 0), command[:, 3:7])


reorient_command = Term(
    torch=Implementation(compute=_reorient_command_torch, update=_resample_on_success_torch),
    warp=Implementation(compute=_reorient_command, update=_resample_on_success),
    shape=("worlds", 7),
    state={"goals": State()},
    random=True,
)
"""Goal pose of the object: its default position plus ``init_pos_offset``, and an orientation drawn uniformly from
SO(3), as MDP1's ``ReorientCommand``.

Every step after the rewards, a world whose orientation error is below ``success_threshold`` draws a new goal
orientation and counts a reached goal in its state ``goals``. Rewards therefore see the goal that the step reached.
Command state outlives resets, so a sample, which comes only with a reset, restarts the count.
"""


@wp.func
def _success_rate(world: int, goals: wp.array(dtype=float)) -> float:
    return goals[world] / (goals[world] + 1.0)


success_rate = Term(torch=lambda goals: goals / (goals + 1.0), warp=_success_rate)
"""Fraction of the goals of the episode that were reached: a goal stays outstanding when the episode ends."""


# Rewards and terminations.


@wp.func
def _inverse_error(world: int, error: wp.array(dtype=float), eps: float) -> float:
    return 1.0 / (error[world] + eps)


inverse_error = Term(torch=lambda error, *, eps: 1.0 / (error + eps), warp=_inverse_error)
"""``1 / (error + eps)``, MDP1's ``track_orientation_inv_l2`` with the orientation error bound as ``error``."""


@wp.func
def _at_most(world: int, value: wp.array(dtype=float), threshold: float) -> float:
    return wp.where(value[world] <= threshold, 1.0, 0.0)


at_most = Term(torch=lambda value, *, threshold: (value <= threshold).float(), warp=_at_most)
"""1 where ``value`` is at most ``threshold``, else 0: MDP1's ``success_bonus`` with the orientation error."""


@wp.func
def _above(world: int, value: wp.array(dtype=float), threshold: float) -> bool:
    return value[world] > threshold


above = Term(torch=lambda value, *, threshold: value > threshold, warp=_above)
"""Whether ``value`` is above ``threshold``: MDP1's ``object_away_from_goal`` with the position error."""


# Observations.


@wp.func
def _root_lin_vel_w(world: int, axis: int, root_com_vel_w: wp.array(dtype=wp.spatial_vectorf)) -> float:
    return wp.spatial_top(root_com_vel_w[world])[axis]


root_lin_vel_w = Term(torch=lambda root_com_vel_w: root_com_vel_w[:, :3], warp=_root_lin_vel_w, shape=("worlds", 3))
"""Linear velocity of the center of mass in the world frame [m/s]."""


@wp.func
def _root_ang_vel_w(world: int, axis: int, root_com_vel_w: wp.array(dtype=wp.spatial_vectorf)) -> float:
    return wp.spatial_bottom(root_com_vel_w[world])[axis]


root_ang_vel_w = Term(torch=lambda root_com_vel_w: root_com_vel_w[:, 3:6], warp=_root_ang_vel_w, shape=("worlds", 3))
"""Angular velocity in the world frame [rad/s]."""


@wp.func
def _goal_quat_diff(
    world: int, element: int, command: wp.array2d(dtype=float), object_pose_w: wp.array(dtype=wp.transformf)
) -> float:
    goal_conjugate = wp.quatf(-command[world, 3], -command[world, 4], -command[world, 5], command[world, 6])
    return (wp.transform_get_rotation(object_pose_w[world]) * goal_conjugate)[element]


goal_quat_diff = Term(
    torch=lambda command, object_pose_w: math_utils.quat_mul(
        object_pose_w[:, 3:7], math_utils.quat_conjugate(command[:, 3:7])
    ),
    warp=_goal_quat_diff,
    shape=("worlds", 4),
)
"""Orientation of the object times the conjugate of the goal orientation, ``(x, y, z, w)``."""


@wp.func
def _body_pose_e(
    world: int,
    body: int,
    element: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    pose = body_link_pose_w[world, body_ids[body]]
    if element < 3:
        return wp.transform_get_translation(pose)[element] - env_origins[world][element]
    return wp.transform_get_rotation(pose)[element - 3]


def _body_pose_e_torch(body_link_pose_w: torch.Tensor, env_origins: torch.Tensor, body_ids: torch.Tensor):
    pose = body_link_pose_w[:, body_ids]
    return torch.cat([pose[..., :3] - env_origins[:, None], pose[..., 3:7]], dim=-1)


body_pose_e = Term(torch=_body_pose_e_torch, warp=_body_pose_e, shape=("worlds", "body_ids", 7))
"""Pose ``(x, y, z, qx, qy, qz, qw)`` of each of the ``body_ids`` bodies, its position relative to the environment
origin, as MDP1's ``body_pose_w``."""


@wp.func
def _body_vel_w(
    world: int,
    body: int,
    element: int,
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_ids: wp.array(dtype=wp.int32),
) -> float:
    return body_com_vel_w[world, body_ids[body]][element]


body_vel_w = Term(
    torch=lambda body_com_vel_w, body_ids: body_com_vel_w[:, body_ids],
    warp=_body_vel_w,
    shape=("worlds", "body_ids", 6),
)
"""Linear and angular velocity of the center of mass of each of the ``body_ids`` bodies in the world frame."""


# Resets.


@wp.func
def _reset_object(
    world: int,
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    default_root_pose: wp.array(dtype=wp.transformf),
    default_root_vel: wp.array(dtype=wp.spatial_vectorf),
    env_origins: wp.array(dtype=wp.vec3f),
    position_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
    rng: wp.int32,
):
    position = wp.transform_get_translation(default_root_pose[world]) + env_origins[world]
    for axis in range(3):
        position[axis] = position[axis] + wp.randf(
            wp.rand_init(rng, axis), position_range[axis, 0], position_range[axis, 1]
        )
    root_link_pose_w[world] = wp.transformf(position, _random_quat(rng, 3))
    root_com_vel_w[world] = default_root_vel[world]


def _reset_object_torch(
    mask: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    default_root_pose: torch.Tensor,
    default_root_vel: torch.Tensor,
    env_origins: torch.Tensor,
    rng: torch.Tensor,
    *,
    position_range: tuple[tuple[float, float], ...],
) -> None:
    offset = torch.stack([uniform(rng, low, high, offset=axis) for axis, (low, high) in enumerate(position_range)], -1)
    pose = torch.cat([default_root_pose[:, :3] + env_origins + offset, _random_quat_torch(rng, 3)], dim=-1)
    root_link_pose_w.copy_(torch.where(mask[:, None], pose, root_link_pose_w))
    root_com_vel_w.copy_(torch.where(mask[:, None], default_root_vel, root_com_vel_w))


reset_object = Term(torch=_reset_object_torch, warp=_reset_object, random=True)
"""Set the object to its default position plus uniform offsets from ``position_range`` (x, y, z pairs [m]), an
orientation drawn uniformly from SO(3), and its default velocity, as MDP1's
``reset_root_state_with_random_orientation``."""


@wp.func
def _reset_hand(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    joint_pos_target: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    default_joint_vel: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
    joint_position_noise: float,
    joint_velocity_noise: float,
    rng: wp.int32,
):
    num_joints = joint_ids.shape[0]
    for k in range(num_joints):
        j = joint_ids[k]
        limits = soft_joint_pos_limits[world, j]
        default = default_joint_pos[world, j]
        fraction = wp.randf(wp.rand_init(rng, k))
        delta = limits[0] - default + (limits[1] - limits[0]) * fraction
        position = wp.clamp(default + joint_position_noise * delta, limits[0], limits[1])
        velocity_sample = wp.randf(wp.rand_init(rng, num_joints + k), -1.0, 1.0)
        joint_pos[world, j] = position
        joint_pos_target[world, j] = position
        joint_vel[world, j] = default_joint_vel[world, j] + joint_velocity_noise * velocity_sample


def _reset_hand_torch(
    mask: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    joint_pos_target: torch.Tensor,
    default_joint_pos: torch.Tensor,
    default_joint_vel: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    rng: torch.Tensor,
    *,
    joint_position_noise: float,
    joint_velocity_noise: float,
) -> None:
    num_joints = len(joint_ids)
    limits = soft_joint_pos_limits[:, joint_ids]
    default = default_joint_pos[:, joint_ids]
    delta = limits[..., 0] - default + (limits[..., 1] - limits[..., 0]) * uniform(rng, 0.0, 1.0, (num_joints,))
    position = (default + joint_position_noise * delta).clamp(limits[..., 0], limits[..., 1])
    velocity_sample = uniform(rng, -1.0, 1.0, (num_joints,), offset=num_joints)
    velocity = default_joint_vel[:, joint_ids] + joint_velocity_noise * velocity_sample
    for field, value in ((joint_pos, position), (joint_pos_target, position), (joint_vel, velocity)):
        field[:, joint_ids] = torch.where(mask[:, None], value, field[:, joint_ids])


reset_hand = Term(torch=_reset_hand_torch, warp=_reset_hand, random=True)
"""Reset the hand's joints and the position targets that track them, as MDP1's ``reset_reorient_hand``.

Each joint moves from its default position a fraction ``joint_position_noise`` of the way toward a point drawn
uniformly between its soft limits, and its velocity is its default plus a uniform draw in
``[-joint_velocity_noise, joint_velocity_noise]``.
"""
