# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the Franka lift task that the Kuka Allegro lift's terms do not cover.

The MDP2 counterparts of MDP1's Franka-specific lift terms: the aligned pre-grasp and the shared gripper-width resets,
the abnormal-state termination at twice the solver's joint speed limits, and the motion penalties whose weights move
with the curriculum.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp
from isaaclab_experimental.mdp2 import State, Term, TermContext

import isaaclab.sim as sim_utils
from isaaclab import cloner

# Candidate start states, which only the prefill of the reset bank runs, on the Warp backend.


@wp.func
def _reset_joints_shared_offset(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    default_joint_pos: wp.array2d(dtype=float),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    joint_ids: wp.array(dtype=wp.int32),
    position_range: wp.vec2f,
    rng: wp.int32,
):
    offset = wp.randf(wp.rand_init(rng, 0), position_range[0], position_range[1])
    for k in range(joint_ids.shape[0]):
        j = joint_ids[k]
        limits = soft_joint_pos_limits[world, j]
        joint_pos[world, j] = wp.clamp(default_joint_pos[world, j] + offset, limits[0], limits[1])
        joint_vel[world, j] = 0.0


reset_joints_shared_offset = Term(warp=_reset_joints_shared_offset, random=True)
"""Reset the ``joint_ids`` joints to their defaults plus one offset from ``position_range`` per world, at rest.

For coupled joints, such as the two fingers of a gripper driven through an equality constraint: independent draws
write states that violate the constraint, which the solver snaps shut when the episode starts.
"""


def _grasp_geometry(shape: sim_utils.SpawnerCfg) -> tuple:
    """Identify a shape by its geometry, independently of mesh authoring and prototype order, as MDP1 does."""
    if isinstance(shape, (sim_utils.CuboidCfg, sim_utils.MeshCuboidCfg)):
        return ("cuboid", *shape.size)
    if isinstance(shape, (sim_utils.SphereCfg, sim_utils.MeshSphereCfg)):
        return ("sphere", shape.radius)
    if isinstance(shape, (sim_utils.CapsuleCfg, sim_utils.MeshCapsuleCfg)):
        return ("capsule", shape.radius, shape.height, shape.axis)
    raise ValueError(f"reset_to_grasp does not support shape {type(shape).__name__}.")


def _init_grasps(ctx: TermContext, *, grasps: tuple, **params) -> None:
    """Store the opening and the object orientation of each world's pre-grasp, by the object the world spawned."""
    index_of = {_grasp_geometry(shape): index for index, (shape, _, _) in enumerate(grasps)}
    if len(index_of) != len(grasps):
        raise ValueError("reset_to_grasp needs one pre-grasp per object geometry.")
    openings = torch.tensor([opening for _, opening, _ in grasps], dtype=torch.float32)
    orientations = torch.tensor([orientation for _, _, orientation in grasps], dtype=torch.float32)

    target = ctx.entity("object_pose_w")
    plan = sim_utils.SimulationContext.instance().get_clone_plan()
    variant = np.full(ctx.num_worlds, -1, dtype=np.int64)
    for prototype in cloner.path.get_asset_prototypes(plan, target.cfg.prim_path):
        spawn = plan.asset_cfgs[prototype].spawn
        shape = spawn.assets_cfg[0] if isinstance(spawn, sim_utils.MultiAssetSpawnerCfg) else spawn
        geometry = _grasp_geometry(shape)
        if geometry not in index_of:
            raise ValueError(f"reset_to_grasp has no pre-grasp for the object geometry {geometry}.")
        worlds, _ = cloner.query.get_asset_prototype_unique_world_index(plan.topology, int(prototype))
        variant[worlds[worlds >= 0]] = index_of[geometry]
    if (variant < 0).any():
        raise ValueError("reset_to_grasp found no object in some worlds.")

    variant = torch.as_tensor(variant)
    ctx.state["opening"].copy_(openings[variant])
    ctx.state["orientation"].copy_(orientations[variant])


@wp.func
def _reset_to_grasp(
    world: int,
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    gripper_ids: wp.array(dtype=wp.int32),
    opening: wp.array(dtype=float),
    orientation: wp.array2d(dtype=float),
    position_range: wp.types.matrix(shape=(3, 2), dtype=wp.float32),
    probability: float,
    rng: wp.int32,
):
    if wp.randf(wp.rand_init(rng, 0)) >= probability:
        return

    offset = wp.vec3f()
    for axis in range(3):
        offset[axis] = wp.randf(wp.rand_init(rng, 1 + axis), position_range[axis, 0], position_range[axis, 1])

    hand = body_link_pose_w[world, body_ids[0]]
    local = wp.quatf(orientation[world, 0], orientation[world, 1], orientation[world, 2], orientation[world, 3])
    position = wp.transform_point(hand, offset)
    object_pose_w[world] = wp.transformf(position, wp.transform_get_rotation(hand) * local)
    object_vel_w[world] = wp.spatial_vectorf()
    for k in range(gripper_ids.shape[0]):
        joint_pos[world, gripper_ids[k]] = opening[world]
        joint_vel[world, gripper_ids[k]] = 0.0


reset_to_grasp = Term(
    warp=_reset_to_grasp,
    random=True,
    init=_init_grasps,
    state={"opening": State(persistent=True), "orientation": State(shape=("worlds", 4), persistent=True)},
)
"""Place the object in an aligned pre-grasp of the gripper, in a share ``probability`` of the worlds.

``grasps`` pairs each object shape with its finger opening [m] and its orientation ``(x, y, z, w)`` in the frame of the
first of the ``body_ids`` bodies, the hand; the object's position is the hand's plus a uniform offset from
``position_range`` in the hand's frame. The ``gripper_ids`` joints open to the shape's opening, at rest. The event must
ask for a commit, to read the hand pose that the joint reset gave. Like MDP1's ``reset_to_grasp``.
"""


# Terminations.


def _init_joint_vel_limits(ctx: TermContext, **params) -> None:
    """Store the solver's joint speed limits of the ``joint_ids`` joints, which the scene does not expose as a field."""
    robot = ctx.entity("joint_ids")
    ctx.state["joint_vel_limits"].copy_(robot.data.joint_vel_limits.torch[:, ctx.inputs["joint_ids"].long()])


@wp.func
def _abnormal_robot_state(
    world: int,
    joint_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    joint_vel_limits: wp.array2d(dtype=float),
    limit_scale: float,
) -> float:
    for k in range(joint_ids.shape[0]):
        if wp.abs(joint_vel[world, joint_ids[k]]) > joint_vel_limits[world, k] * limit_scale:
            return 1.0
    return 0.0


def _abnormal_robot_state_torch(
    joint_vel: torch.Tensor, joint_ids: torch.Tensor, joint_vel_limits: torch.Tensor, *, limit_scale: float
) -> torch.Tensor:
    return (joint_vel[:, joint_ids].abs() > joint_vel_limits * limit_scale).any(-1).float()


abnormal_robot_state = Term(
    torch=_abnormal_robot_state_torch,
    warp=_abnormal_robot_state,
    init=_init_joint_vel_limits,
    state={"joint_vel_limits": State(shape=("worlds", "joint_ids"), persistent=True)},
)
"""1 where a ``joint_ids`` joint moves faster than ``limit_scale`` times its solver speed limit, else 0.

MDP1's Franka ``abnormal_robot_state`` with ``limit_scale=2``: the actuators' soft limits are nominal policy limits,
and only speeds beyond the solver's limits signal unstable physics.
"""


# Rewards.


@wp.func
def _scheduled_penalty(
    world: int,
    value: wp.array(dtype=float),
    progress: wp.array(dtype=float),
    initial_weight: float,
    final_weight: float,
) -> float:
    return value[world] * (initial_weight + (final_weight - initial_weight) * progress[world])


def _scheduled_penalty_torch(
    value: torch.Tensor, progress: torch.Tensor, *, initial_weight: float, final_weight: float
) -> torch.Tensor:
    return value * (initial_weight + (final_weight - initial_weight) * progress)


scheduled_penalty = Term(torch=_scheduled_penalty_torch, warp=_scheduled_penalty)
"""A ``value`` weighted from ``initial_weight`` to ``final_weight`` by a curriculum's ``progress`` input.

The use's own weight stays 1: MDP1 moves the reward's weight itself, at once in every environment, with its curriculum's
mean difficulty.
"""
