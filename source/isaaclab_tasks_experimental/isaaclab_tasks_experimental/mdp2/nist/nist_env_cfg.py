# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assembly with reset-selectable assembly variants, written with MDP2.

The scene, the physics, and the policy are the manager-based task's, :class:`~isaaclab_tasks.contrib.nist.nist_env_cfg.
NISTEnvCfg`. The task's start states are no longer drawn at each reset by an accumulator that runs inside the
environment: a bank of them is generated once, by the manager-based task's reset terms, and a reset copies a state
from it, drawn by the manager-based task's success-guided sampling.
"""

from pathlib import Path

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp

from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.envs.reset.sampling_scores_cfg import BalancedStrataScoreCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES
from isaaclab_tasks.contrib.nist.nist_env_cfg import NISTEnvCfg
from isaaclab_tasks.contrib.nist.nist_scene_cfg import NISTSceneCfg

from . import generators, terms
from .manager_reference import DECIMATION

EPISODE_LENGTH_S = 14.0
STATE_TABLE_SIZE = 8192
"""The manager-based task's number of reset states, shared by its reset strategies and assembly variants."""

BETA_TARGET, BETA_KAPPA = 0.66, 1.0
RESET_SAMPLER = ResetStateSamplerCfg(
    history_length=50,
    scores=[
        BalancedStrataScoreCfg(
            strata_shape=(len(generators.STRATEGIES), len(ASSEMBLY_VARIANT_NAMES)),
            scores=[
                # The manager-based task's Beta score at its normalization, with its uniform floor.
                BetaSamplingScoreCfg(
                    target=BETA_TARGET,
                    kappa=BETA_KAPPA,
                    weight=BETA_TARGET ** (BETA_KAPPA * BETA_TARGET)
                    * (1 - BETA_TARGET) ** (BETA_KAPPA * (1 - BETA_TARGET)),
                )
            ],
            uniform_weight=1e-4,
        )
    ],
    uniform_weight=0.0,
)

robot = mdp2.Entity("robot")
board = mdp2.Entity("nistboard")
fixed = mdp2.Entity("fixed_asset")
held = mdp2.Entity("held_asset")
scene = mdp2.Entity("scene")
assembly_contact = mdp2.Entity("assembly_contact")
arm_joints = robot.joints("panda_joint[1-7]")
finger_joints = robot.joints("panda_finger_.*")


def material(entity: mdp2.Entity, friction_range: tuple[float, float]) -> mdp2.Event:
    """A startup event that draws the friction of each collision shape of an asset, per world."""
    bodies = entity.bodies(".*")
    return mdp2.Event(
        mdp.randomize_rigid_body_material,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": entity, "body_ids": bodies},
        params={"friction_range": friction_range, "restitution_range": (0.0, 0.0), "num_buckets": None},
    )


RESET_OUTPUTS = {
    "joint_pos": robot.joint_pos,
    "joint_vel": robot.joint_vel,
    "board_pose": board.root_link_pose_w,
    "board_vel": board.root_com_vel_w,
    "fixed_variant": fixed.mesh_variant_ids,
    "fixed_pose": fixed.root_link_pose_w,
    "fixed_vel": fixed.root_com_vel_w,
    "held_variant": held.mesh_variant_ids,
    "held_pose": held.root_link_pose_w,
    "held_vel": held.root_com_vel_w,
    "label": mdp2.commands.reset_label,
}

STATES_PER_STRATEGY = STATE_TABLE_SIZE // len(generators.STRATEGIES)
RESET_SOURCE = generators.CachedStates(
    mdp.FromSources(
        [
            mdp.FromTask(
                generators.generator_task(strategy),
                num_states=STATES_PER_STRATEGY,
                strata={"held_variant": len(ASSEMBLY_VARIANT_NAMES)},
                # Only the grasp-settling strategy steps the physics.
                steps=0,
            )
            for strategy in generators.STRATEGIES
        ]
    ),
    Path.home() / ".cache" / "isaaclab" / f"nist_mdp2_reset_bank_{STATES_PER_STRATEGY}.pt",
)

NIST_TASK = mdp2.TaskCfg(
    actions={
        # The manager-based task's relative joint positions: the target is the joint position at each physics step plus
        # the scaled action.
        "arm_action": mdp2.DirectAction(
            robot.joint_pos_target,
            scale={"panda_joint[1-6]": 0.02, "panda_joint7": 0.2},
            offset=robot.joint_pos,
            subset=arm_joints,
        ),
        "gripper_action": mdp2.Action(
            mdp.binary_joint_position,
            inputs={"joint_ids": finger_joints},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": 0.04, "close_position": 0.0, "threshold": 0.0, "close_above": False},
        ),
    },
    commands={"reset_label": mdp2.Command(terms.reset_label)},
    observations={
        "policy": {
            "held_asset_in_fixed_asset_frame": mdp2.Observation(
                terms.held_asset_in_fixed_asset_frame,
                inputs={
                    "target_pose_w": held.body_link_pose_w,
                    "root_pose_w": fixed.body_link_pose_w,
                    "variant_ids": fixed.mesh_variant_ids,
                },
                params={"target_offset": "held_align", "root_offset": "fixed_tip"},
                history_length=5,
            ),
            "end_effector_vel_lin_ang_b": mdp2.Observation(
                terms.body_velocity_b,
                inputs={
                    "body_com_vel_w": robot.body_com_vel_w,
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": robot.bodies("panda_hand"),
                    "robot": robot,
                },
                params={"offset": PANDA_HAND.gripper_center_grasp_point.pos},
                history_length=5,
            ),
            "joint_pos": mdp2.Observation(
                mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(".*")}, history_length=5
            ),
            "prev_action": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}, history_length=5),
        },
        "perception": {
            "scene_point_cloud": mdp2.Observation(
                terms.scene_point_cloud_b,
                inputs={
                    "fixed": fixed,
                    "held": held,
                    "robot": robot,
                    "fixed_pose_w": fixed.body_link_pose_w,
                    "held_pose_w": held.body_link_pose_w,
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "variant_ids": fixed.mesh_variant_ids,
                },
                params={"num_points": (256, 256, 256), "num_values": 3 * 768, "seed": 42},
                clip=(-2.0, 2.0),
            ),
        },
    },
    quantities={
        "success": mdp2.Quantity(
            terms.insertion_success,
            inputs={
                "fixed_pose_w": fixed.root_link_pose_w,
                "held_pose_w": held.root_link_pose_w,
                "variant_ids": fixed.mesh_variant_ids,
            },
            params={"success_threshold": 0.001},
            record="Metrics/success_rate",
        ),
        "abnormal": mdp2.Quantity(
            terms.joint_vel_above_limit,
            inputs={
                "joint_vel": robot.joint_vel,
                "soft_joint_vel_limits": robot.soft_joint_vel_limits,
                "joint_ids": robot.joints("panda_joint[1-7]"),
            },
        ),
        "solver_reset_required": mdp2.Quantity(terms.solver_faults),
        # Worlds whose rewards count: a world whose solver failed gets none, NaN penalties included.
        "rewarded": mdp2.Quantity(terms.complement, inputs={"value": mdp2.quantities.solver_reset_required}),
    },
    rewards={
        "action_l2": mdp2.Reward(
            terms.action_l2_clamped, inputs={"actions": mdp2.last_action}, weight=-1e-4, scale=mdp2.quantities.rewarded
        ),
        "action_rate_l2": mdp2.Reward(
            terms.action_rate_l2_clamped,
            inputs={"actions": mdp2.last_action},
            weight=-1e-4,
            scale=mdp2.quantities.rewarded,
        ),
        "joint_effort": mdp2.Reward(
            mdp.joint_torques_l2,
            inputs={"applied_effort": robot.applied_effort, "joint_ids": robot.joints("panda_joint[1-6]")},
            weight=-1e-4,
            scale=mdp2.quantities.rewarded,
        ),
        "early_termination": mdp2.Reward(
            mdp.value, inputs={"value": mdp2.quantities.abnormal}, weight=-0.01, scale=mdp2.quantities.rewarded
        ),
        "success_reward": mdp2.Reward(
            mdp.value, inputs={"value": mdp2.quantities.success}, weight=25.0, scale=mdp2.quantities.rewarded
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=EPISODE_LENGTH_S),
        "assembly_contact_force": mdp2.Termination(
            terms.contact_force_above,
            inputs={"force_matrix_w": assembly_contact.force_matrix_w},
            params={"threshold": 50.0},
        ),
        "oob": mdp2.Termination(
            terms.out_of_bound,
            inputs={"root_link_pose_w": held.root_link_pose_w, "env_origins": scene.env_origins},
            params={"in_bound_range": ((0.0, 1.0), (-0.675, 0.675), (-0.05, 1.0))},
        ),
        "abnormal": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.abnormal}),
        "success": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.success}),
        "solver_reset_required": mdp2.Termination(
            mdp.is_positive, inputs={"value": mdp2.quantities.solver_reset_required}
        ),
    },
    events={
        "held_asset_material": material(held, (0.4, 1.0)),
        "fixed_asset_material": material(fixed, (0.4, 1.0)),
        "robot_material": material(robot, (0.75, 0.75)),
        "reset": mdp2.Event(
            mdp.reset_to_states,
            inputs={
                "succeeded": mdp2.quantities.success,
                "terminated": mdp2.terminated,
                "time_out": mdp2.time_out,
                "env_origins": scene.env_origins,
            },
            outputs=RESET_OUTPUTS,
            params={
                "source": RESET_SOURCE,
                "shared": True,
                "strata": {"label": len(generators.STRATEGIES), "held_variant": len(ASSEMBLY_VARIANT_NAMES)},
                "sampler": RESET_SAMPLER,
            },
        ),
    },
)


@configclass
class NISTMDP2EnvCfg(MDP2RLEnvCfg):
    """NIST assembly with reset-selectable assembly variants, written with MDP2."""

    scene: NISTSceneCfg = NISTSceneCfg()
    sim: SimulationCfg = NISTEnvCfg().sim
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = NIST_TASK
