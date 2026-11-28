# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Allegro hand reorientation: turn a cube in the hand to a goal orientation, then to the next one."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.reorient.config.allegro_hand.allegro_hand_common import PhysicsCfg
from isaaclab_tasks.core.reorient.config.allegro_hand.allegro_hand_manager_env_cfg import AllegroHandManagerSceneCfg
from isaaclab_tasks.core.reorient.reorient_manager_env_cfg import REORIENT_SIM_CFG
from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets.robots.allegro import ALLEGRO_FINGERTIP_BODY_NAMES

from . import mdp as reorient

DECIMATION = 4
SUCCESS_THRESHOLD = 0.2
"""Orientation error below which the goal is reached [rad]."""

robot = mdp2.Entity("robot")
cube = mdp2.Entity("object")
scene = mdp2.Entity("scene")
joints = robot.joints(".*")
fingertips = robot.bodies(*ALLEGRO_FINGERTIP_BODY_NAMES)

goal = {"command": mdp2.commands.object_pose, "object_pose_w": cube.root_link_pose_w}
orientation_error = {"error": mdp2.quantities.orientation_error}

TASK = mdp2.TaskCfg(
    actions={
        "joint_pos": mdp2.Action(
            reorient.joint_position_to_limits,
            inputs={"soft_joint_pos_limits": robot.soft_joint_pos_limits, "joint_ids": joints},
            outputs={"joint_pos_target": robot.joint_pos_target},
        ),
    },
    commands={
        "object_pose": mdp2.Command(
            reorient.reorient_command,
            inputs={"default_root_pose": cube.default_root_pose, "object_pose_w": cube.root_link_pose_w},
            params={"init_pos_offset": (0.0, 0.0, -0.04), "success_threshold": SUCCESS_THRESHOLD},
        ),
    },
    quantities={
        "orientation_error": mdp2.Quantity(reorient.orientation_error, inputs=goal),
        "position_error": mdp2.Quantity(reorient.position_error, inputs={**goal, "env_origins": scene.env_origins}),
        "success_rate": mdp2.Quantity(
            reorient.success_rate, inputs={"goals": mdp2.term_state("commands.object_pose", "goals")}, record=True
        ),
    },
    # The order of MDP1's policy group: the object and its goal, then the hand, then the last action.
    observations={
        "policy": {
            "object_pos": mdp2.Observation(
                mdp.root_pos_w, inputs={"root_link_pose_w": cube.root_link_pose_w, "env_origins": scene.env_origins}
            ),
            "object_quat": mdp2.Observation(
                mdp.root_quat_w, inputs={"root_link_pose_w": cube.root_link_pose_w}, params={"make_quat_unique": False}
            ),
            "object_lin_vel": mdp2.Observation(reorient.root_lin_vel_w, inputs={"root_com_vel_w": cube.root_com_vel_w}),
            "object_ang_vel": mdp2.Observation(
                reorient.root_ang_vel_w, inputs={"root_com_vel_w": cube.root_com_vel_w}, scale=0.2
            ),
            "goal_pose": mdp2.Observation(mdp.generated_commands, inputs={"command": mdp2.commands.object_pose}),
            "goal_quat_diff": mdp2.Observation(reorient.goal_quat_diff, inputs=goal),
            "joint_pos": mdp2.Observation(
                mdp.joint_pos_limit_normalized,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                    "joint_ids": joints,
                },
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}, scale=0.2
            ),
            "fingertip_pose": mdp2.Observation(
                reorient.body_pose_e,
                inputs={
                    "body_link_pose_w": robot.body_link_pose_w,
                    "env_origins": scene.env_origins,
                    "body_ids": fingertips,
                },
            ),
            "fingertip_vel": mdp2.Observation(
                reorient.body_vel_w, inputs={"body_com_vel_w": robot.body_com_vel_w, "body_ids": fingertips}
            ),
            "last_action": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        },
    },
    rewards={
        "track_orientation_inv_l2": mdp2.Reward(
            reorient.inverse_error, inputs=orientation_error, params={"eps": 0.1}, weight=1.0
        ),
        "success_bonus": mdp2.Reward(
            reorient.at_most,
            inputs={"value": mdp2.quantities.orientation_error},
            params={"threshold": SUCCESS_THRESHOLD},
            weight=250.0,
        ),
        "track_pos_l2": mdp2.Reward(mdp.value, inputs={"value": mdp2.quantities.position_error}, weight=-10.0),
        "action_l2": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-0.0002),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=10.0),
        "object_out_of_reach": mdp2.Termination(
            reorient.above, inputs={"value": mdp2.quantities.position_error}, params={"threshold": 0.24}
        ),
    },
    events={
        "reset_object": mdp2.Event(
            reorient.reset_object,
            inputs={
                "default_root_pose": cube.default_root_pose,
                "default_root_vel": cube.default_root_vel,
                "env_origins": scene.env_origins,
            },
            outputs={"root_link_pose_w": cube.root_link_pose_w, "root_com_vel_w": cube.root_com_vel_w},
            params={"position_range": ((-0.01, 0.01), (-0.01, 0.01), (-0.01, 0.01))},
        ),
        "reset_hand": mdp2.Event(
            reorient.reset_hand,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "default_joint_vel": robot.default_joint_vel,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": joints,
            },
            outputs={
                "joint_pos": robot.joint_pos,
                "joint_vel": robot.joint_vel,
                "joint_pos_target": robot.joint_pos_target,
            },
            params={"joint_position_noise": 0.2, "joint_velocity_noise": 0.0},
        ),
    },
)
"""The MDP of MDP1's ``Isaac-Reorient-Cube-Allegro`` task with its default events, which reset without
randomization."""

_PHYSICS = PhysicsCfg()


@configclass
class AllegroHandReorientPhysicsCfg(PresetCfg):
    """Newton physics presets of the Allegro hand reorientation task, those of the MDP1 task.

    ``physics=newton_mjwarp_nerd`` predicts the free motion of the hand with a neural model inside MuJoCo Warp, which
    still solves the contacts and moves the cube.
    """

    newton_mjwarp: NewtonCfg = _PHYSICS.newton_mjwarp
    newton_mjwarp_nerd: NewtonCfg = _PHYSICS.newton_mjwarp_nerd
    default: NewtonCfg = _PHYSICS.newton_mjwarp


@configclass
class AllegroHandReorientEnvCfg(MDP2RLEnvCfg):
    """Configuration of the Allegro hand reorientation environment."""

    sim: SimulationCfg = replace(REORIENT_SIM_CFG, render_interval=DECIMATION, physics=AllegroHandReorientPhysicsCfg())
    scene: AllegroHandManagerSceneCfg = AllegroHandManagerSceneCfg()
    task: mdp2.TaskCfg = TASK
    decimation: int = DECIMATION
