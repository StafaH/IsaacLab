# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 terms of the NIST assembly task: counterparts of the manager-based task's observation, progress, reward, and
termination terms. The observation kernels are the manager-based task's own, so that both tasks compute alike."""

from __future__ import annotations

from typing import Any

import torch
import warp as wp
from isaaclab_experimental import mdp2

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import _OFFSET_NAMES as OFFSET_NAMES
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _relative_asset_pose as relative_asset_pose,
)
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _sample_articulation_points as sample_articulation_points,
)
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _sample_variant_points as sample_variant_points,
)
from isaaclab_tasks.contrib.nist.mdp.observations import (
    _scene_point_cloud_in_root_frame as scene_point_cloud_in_root_frame,
)

from .manager_reference import scene_env

# Commands.


@wp.func
def keep_label(world: int, command: wp.array(dtype=float)):
    pass


reset_label = mdp2.Term(warp=keep_label, shape=("worlds",))
"""The reset strategy that the episode's state came from, as an index of :data:`RESET_LABELS`. Resampling keeps it:
the reset restores it with the state."""


@wp.func
def uniform_steps_warp(world: int, command: wp.array(dtype=float), rng: wp.int32, low: int, high: int):
    command[world] = float(wp.randi(wp.rand_init(rng, 0), low, high + 1))


uniform_steps = mdp2.Term(warp=uniform_steps_warp, shape=("worlds",), random=True)
"""A whole number of physics steps drawn uniformly from ``[low, high]`` at each reset, such as an episode's actuation
delay."""


# Observations.


def variant_offsets(device: str) -> wp.array:
    """The frame offsets of every assembly variant, in the order of ``OFFSET_NAMES``: ``(variants, 6)`` transforms."""
    offsets = [
        [
            variant.board_offset.pose,
            variant.fixed_tip.pose,
            variant.held_align.pose,
            variant.held_grasp_point.pose,
            variant.held_grasp_middle.pose,
            AssemblyProfile(variant.profile).assembled_offset.pose,
        ]
        for variant in ASSEMBLY_VARIANTS
    ]
    return wp.from_torch(torch.tensor(offsets, device=device), dtype=wp.transformf)


def init_relative_pose(ctx: mdp2.TermContext, *, target_offset: str, root_offset: str, **_: Any) -> None:
    table = variant_offsets(str(ctx.inputs["variant_ids"].device))
    ctx.cache["target_offsets"] = table[:, OFFSET_NAMES.index(target_offset)]
    ctx.cache["root_offsets"] = table[:, OFFSET_NAMES.index(root_offset)]


def held_asset_in_fixed_asset_frame_warp(
    target_pose_w: wp.array2d(dtype=wp.transformf),
    root_pose_w: wp.array2d(dtype=wp.transformf),
    variant_ids: wp.array(dtype=wp.int32),
    cache: dict[str, Any],
    out: wp.array2d(dtype=float),
    **_: Any,
) -> None:
    poses = wp.array(ptr=out.ptr, shape=(out.shape[0],), dtype=wp.transformf, device=out.device, copy=False)
    wp.launch(
        relative_asset_pose,
        dim=out.shape[0],
        inputs=[
            target_pose_w,
            root_pose_w,
            variant_ids,
            cache["target_offsets"],
            cache["root_offsets"],
            wp.vec2i(0, 0),
        ],
        outputs=[poses],
        device=out.device,
    )


held_asset_in_fixed_asset_frame = mdp2.Term(
    warp=held_asset_in_fixed_asset_frame_warp, shape=("worlds", 7), init=init_relative_pose
)
"""The pose ``(x, y, z, qx, qy, qz, qw)`` of the target asset's ``target_offset`` frame in the root asset's
``root_offset`` frame, with each world's assembly variant's offsets: the manager-based task's
``target_asset_pose_in_root_asset_frame``. Bind both assets' ``body_link_pose_w`` and the ``variant_ids``."""


@wp.kernel(enable_backward=False)
def body_velocity_in_root_frame(
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body: int,
    com_pos_b: wp.vec3f,
    offset: wp.vec3f,
    out: wp.array(dtype=wp.spatial_vectorf),
):
    world = wp.tid()
    velocity = body_com_vel_w[world, body]
    angular = wp.spatial_bottom(velocity)
    rotation = wp.transform_get_rotation(body_link_pose_w[world, body])
    # The velocity of the link frame's origin, then of the point at ``offset`` from it.
    linear = wp.spatial_top(velocity) - wp.cross(angular, wp.quat_rotate(rotation, com_pos_b))
    linear += wp.cross(angular, wp.quat_rotate(rotation, offset))
    root = wp.transform_get_rotation(root_link_pose_w[world])
    out[world] = wp.spatial_vector(wp.quat_rotate_inv(root, linear), wp.quat_rotate_inv(root, angular))


def init_body(ctx: mdp2.TermContext, **_: Any) -> None:
    body_ids = ctx.inputs["body_ids"]
    if len(body_ids) != 1:
        raise ValueError("body_velocity_b selects exactly one body.")
    body = int(body_ids[0])
    robot = ctx.scene_data.entity(ctx.selectors["robot"].name)
    # The center of mass is fixed in the link frame, as no event of the task changes the robot's masses.
    ctx.cache["body_index"] = body
    ctx.cache["com_pos_b"] = wp.vec3f(*robot.data.body_com_pos_b.torch[0, body].tolist())


def body_velocity_b_warp(
    body_com_vel_w: wp.array2d(dtype=wp.spatial_vectorf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    robot: Any,
    cache: dict[str, Any],
    out: wp.array2d(dtype=float),
    *,
    offset: tuple[float, float, float],
    **_: Any,
) -> None:
    velocities = wp.array(ptr=out.ptr, shape=(out.shape[0],), dtype=wp.spatial_vectorf, device=out.device, copy=False)
    wp.launch(
        body_velocity_in_root_frame,
        dim=out.shape[0],
        inputs=[
            body_com_vel_w,
            body_link_pose_w,
            root_link_pose_w,
            cache["body_index"],
            cache["com_pos_b"],
            wp.vec3f(*offset),
        ],
        outputs=[velocities],
        device=out.device,
    )


body_velocity_b = mdp2.Term(warp=body_velocity_b_warp, shape=("worlds", 6), init=init_body)
"""Linear [m/s] and angular [rad/s] velocity of a point at ``offset`` from a body's link frame, in the root frame: the
manager-based task's ``asset_link_velocity_in_root_asset_frame``, from the body's center of mass velocity, which
MDP2 scenes provide: the link velocity is computed lazily, outside the graphs. ``body_ids`` selects one body and
``robot`` binds the articulation."""


def init_scene_point_cloud(ctx: mdp2.TermContext, *, num_points: tuple[int, int, int], seed: int, **_: Any) -> None:
    scene = ctx.scene_data.scene
    env = scene_env(scene, ctx.scene_data.sim)
    fixed, held, robot = (ctx.scene_data.entity(ctx.selectors[name].name) for name in ("fixed", "held", "robot"))
    order = tuple(range(len(ASSEMBLY_VARIANTS)))
    robot_cfg = SceneEntityCfg(ctx.selectors["robot"].name)
    robot_cfg.resolve(scene)
    robot_points, robot_body_ids = sample_articulation_points(env, robot, robot_cfg, num_points[2], seed, None)
    ctx.cache["points"] = (
        wp.from_torch(sample_variant_points(env, fixed, num_points[0], order, seed), dtype=wp.vec3f),
        wp.from_torch(sample_variant_points(env, held, num_points[1], order, seed), dtype=wp.vec3f),
        wp.from_torch(robot_points, dtype=wp.vec3f),
        wp.from_torch(robot_body_ids, dtype=wp.int32),
    )


def scene_point_cloud_b_warp(
    fixed_pose_w: wp.array2d(dtype=wp.transformf),
    held_pose_w: wp.array2d(dtype=wp.transformf),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    variant_ids: wp.array(dtype=wp.int32),
    cache: dict[str, Any],
    out: wp.array2d(dtype=float),
    *,
    num_points: tuple[int, int, int],
    **_: Any,
) -> None:
    total = sum(num_points)
    points = wp.array(ptr=out.ptr, shape=(out.shape[0], total), dtype=wp.vec3f, device=out.device, copy=False)
    fixed_points, held_points, robot_points, robot_body_ids = cache["points"]
    wp.launch(
        scene_point_cloud_in_root_frame,
        dim=(out.shape[0], total),
        inputs=[
            fixed_points,
            held_points,
            robot_points,
            robot_body_ids,
            variant_ids,
            fixed_pose_w,
            held_pose_w,
            body_link_pose_w,
            root_link_pose_w,
            wp.vec3i(*num_points),
        ],
        outputs=[points],
        device=out.device,
    )


scene_point_cloud_b = mdp2.Term(
    warp=scene_point_cloud_b_warp, shape=("worlds", "num_values"), init=init_scene_point_cloud
)
"""Surface points of the fixed asset, the held asset, and the robot's bodies in the robot's root frame, flattened,
sampled once as the manager-based task samples them, with ``seed``. Bind ``fixed``, ``held``, and ``robot``."""


# Quantities.


@wp.func
def wrap_to_pi(angle: float) -> float:
    return wp.mod(angle + wp.pi, 2.0 * wp.pi) - wp.pi


def init_insertion_success(ctx: mdp2.TermContext, **_: Any) -> None:
    table = variant_offsets(str(ctx.inputs["variant_ids"].device))
    ctx.cache["held_align"] = table[:, OFFSET_NAMES.index("held_align")]
    ctx.cache["assembled"] = table[:, OFFSET_NAMES.index("assembled")]


@wp.kernel(enable_backward=False)
def insertion_success_kernel(
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
    variant_ids: wp.array(dtype=wp.int32),
    held_align: wp.array(dtype=wp.transformf),
    assembled: wp.array(dtype=wp.transformf),
    success_threshold: float,
    out: wp.array(dtype=float),
):
    world = wp.tid()
    variant = variant_ids[world]
    held = held_pose_w[world] * held_align[variant]
    fixed = fixed_pose_w[world] * assembled[variant]
    relative = wp.transform_inverse(fixed) * held
    position = wp.transform_get_translation(relative)
    q = wp.transform_get_rotation(relative)
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    roll = wp.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sin_pitch = 2.0 * (qw * qy - qz * qx)
    pitch = wp.where(wp.abs(sin_pitch) >= 1.0, wp.sign(sin_pitch) * 0.5 * wp.pi, wp.asin(sin_pitch))
    tilt = wp.abs(wrap_to_pi(roll)) + wp.abs(wrap_to_pi(pitch))
    lateral = wp.sqrt(position[0] * position[0] + position[1] * position[1])
    out[world] = wp.where(tilt < 0.025 and lateral < 0.0025 and position[2] < success_threshold, 1.0, 0.0)


def insertion_success_warp(
    fixed_pose_w: wp.array(dtype=wp.transformf),
    held_pose_w: wp.array(dtype=wp.transformf),
    variant_ids: wp.array(dtype=wp.int32),
    cache: dict[str, Any],
    out: wp.array(dtype=float),
    *,
    success_threshold: float,
) -> None:
    wp.launch(
        insertion_success_kernel,
        dim=out.shape[0],
        inputs=[
            fixed_pose_w,
            held_pose_w,
            variant_ids,
            cache["held_align"],
            cache["assembled"],
            float(success_threshold),
        ],
        outputs=[out],
        device=out.device,
    )


insertion_success = mdp2.Term(warp=insertion_success_warp, init=init_insertion_success)
"""1 where the held asset's aligned frame sits in the fixed asset's assembled frame within 0.025 rad of tilt, 2.5 mm
laterally, and ``success_threshold`` [m] of depth, else 0: the manager-based task's ``variant_progress_context``,
whose three conditions are its success and its success reward alike."""


@wp.func
def joint_vel_above_limit_warp(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    soft_joint_vel_limits: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
) -> float:
    outside = float(0.0)
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        if wp.abs(joint_vel[world, j]) > soft_joint_vel_limits[world, j]:
            outside = 1.0
    return outside


joint_vel_above_limit = mdp2.Term(warp=joint_vel_above_limit_warp)
"""1 where a joint speed exceeds its soft velocity limit, else 0: MDP1's ``joint_vel_out_of_limit`` as a quantity,
which both a termination and a reward read."""


@wp.kernel(enable_backward=False)
def as_float(values: wp.array(dtype=wp.bool), out: wp.array(dtype=float)):
    world = wp.tid()
    out[world] = wp.where(values[world], 1.0, 0.0)


def mark_solver_faults(backend: Any, faults: wp.array) -> None:
    """Set ``faults`` in worlds whose Newton state or persistent MuJoCo solver buffers are not finite. The scan itself
    rather than the backend's cached mask, which a graph would replay without scanning again."""
    faults.zero_()
    backend.solver_ops.mark_non_finite_worlds(backend.state_0, faults)


def init_solver_faults(ctx: mdp2.TermContext, **_: Any) -> None:
    backend = ctx.scene_data.sim.backend_manager.backend
    ctx.cache["backend"] = backend
    ctx.cache["faults"] = wp.zeros(ctx.num_worlds, dtype=wp.bool, device=backend.device)


def solver_faults_warp(cache: dict[str, Any], out: wp.array(dtype=float)) -> None:
    mark_solver_faults(cache["backend"], cache["faults"])
    wp.launch(as_float, dim=out.shape[0], inputs=[cache["faults"]], outputs=[out], device=out.device)


solver_faults = mdp2.Term(warp=solver_faults_warp, init=init_solver_faults)
"""1 in worlds whose Newton state or persistent MuJoCo solver buffers are not finite, else 0, as the manager-based
task's ``solver_reset_required``."""


@wp.func
def complement_warp(world: int, value: wp.array(dtype=float)) -> float:
    return 1.0 - value[world]


complement = mdp2.Term(warp=complement_warp)
"""``1 - value``, such as the worlds whose rewards count."""


# Rewards.


@wp.func
def action_l2_clamped_warp(world: int, actions: wp.array2d(dtype=float)) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        total += actions[world, k] * actions[world, k]
    return wp.clamp(total, -5000.0, 5000.0)


action_l2_clamped = mdp2.Term(warp=action_l2_clamped_warp)
"""Sum of the squared actions, clamped to 5000, as the manager-based task's ``action_l2_clamped``."""


@wp.func
def action_rate_l2_clamped_warp(
    world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)
) -> float:
    total = float(0.0)
    for k in range(actions.shape[1]):
        change = actions[world, k] - previous_actions[world, k]
        total += change * change
    return wp.clamp(total, -5000.0, 5000.0)


@wp.func
def keep_actions(world: int, actions: wp.array2d(dtype=float), previous_actions: wp.array2d(dtype=float)):
    for k in range(actions.shape[1]):
        previous_actions[world, k] = actions[world, k]


action_rate_l2_clamped = mdp2.Term(
    warp=mdp2.Implementation(compute=action_rate_l2_clamped_warp, update=keep_actions),
    state={"previous_actions": mdp2.State(("worlds", "actions"))},
)
"""Sum of the squared changes of the actions since the last step, clamped to 5000, as the manager-based task's
``action_rate_l2_clamped``. The previous actions are zero after a reset."""


# Terminations.


@wp.kernel(enable_backward=False)
def contact_force_above_kernel(
    force_matrix_w: wp.array3d(dtype=wp.vec3f), threshold: float, out: wp.array(dtype=wp.bool)
):
    world = wp.tid()
    peak = float(0.0)
    for body in range(force_matrix_w.shape[1]):
        for other in range(force_matrix_w.shape[2]):
            peak = wp.max(peak, wp.length(force_matrix_w[world, body, other]))
    out[world] = peak > threshold


def contact_force_above_warp(
    force_matrix_w: wp.array3d(dtype=wp.vec3f), out: wp.array(dtype=wp.bool), *, threshold: float
) -> None:
    wp.launch(
        contact_force_above_kernel,
        dim=out.shape[0],
        inputs=[force_matrix_w, float(threshold)],
        outputs=[out],
        device=out.device,
    )


def contact_force_above_torch(force_matrix_w: torch.Tensor, *, threshold: float) -> torch.Tensor:
    return force_matrix_w.norm(dim=-1).flatten(start_dim=1).max(dim=1)[0] > threshold


contact_force_above = mdp2.Term(torch=contact_force_above_torch, warp=contact_force_above_warp)
"""Whether the largest filtered contact force of a sensor exceeds ``threshold`` [N], as the manager-based task's
``assembly_contact_force``."""


def out_of_bound_torch(
    root_link_pose_w: torch.Tensor, env_origins: torch.Tensor, *, in_bound_range: tuple[tuple[float, float], ...]
) -> torch.Tensor:
    position = root_link_pose_w[:, :3] - env_origins
    outside = ~torch.isfinite(position).all(dim=1)
    for axis, (low, high) in enumerate(in_bound_range):
        outside |= (position[:, axis] < low) | (position[:, axis] > high)
    return outside


@wp.kernel(enable_backward=False)
def out_of_bound_kernel(
    root_link_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    low: wp.vec3f,
    high: wp.vec3f,
    out: wp.array(dtype=wp.bool),
):
    world = wp.tid()
    position = wp.transform_get_translation(root_link_pose_w[world]) - env_origins[world]
    # Written so that a coordinate that is not finite is outside.
    inside = True
    for axis in range(3):
        inside = inside and position[axis] >= low[axis] and position[axis] <= high[axis]
    out[world] = not inside


def out_of_bound_warp(
    root_link_pose_w: wp.array(dtype=wp.transformf),
    env_origins: wp.array(dtype=wp.vec3f),
    out: wp.array(dtype=wp.bool),
    *,
    in_bound_range: tuple[tuple[float, float], ...],
) -> None:
    (x, y, z) = in_bound_range
    wp.launch(
        out_of_bound_kernel,
        dim=out.shape[0],
        inputs=[root_link_pose_w, env_origins, wp.vec3f(x[0], y[0], z[0]), wp.vec3f(x[1], y[1], z[1])],
        outputs=[out],
        device=out.device,
    )


out_of_bound = mdp2.Term(torch=out_of_bound_torch, warp=out_of_bound_warp)
"""Whether an asset's position relative to its environment origin is outside ``in_bound_range``, per axis, or not
finite, as the manager-based task's ``out_of_bound``."""
