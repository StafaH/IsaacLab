# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal C velocity tracking on flat ground, with its learned actuator network."""

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_neural.physics import NeRDSolverCfg
from isaaclab_newton.physics import NewtonCfg

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.contrib.velocity.config.anymal_c.flat_env_cfg import ANYMAL_C_NERD_TARGET_REACH
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg
from isaaclab_tasks.utils import preset

from isaaclab_assets.robots.anymal import ANYMAL_C_CFG

from ..velocity_flat import (
    FLAT_TERRAIN_SCENE,
    FLAT_VELOCITY_TASK,
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    contact_forces,
    joints,
    robot,
    root_state,
    scene,
    velocity_tracking,
)

TASK = replace(
    FLAT_VELOCITY_TASK,
    actions={
        "joint_pos": mdp2.DirectAction(robot.joint_pos_target, scale=0.5, offset=robot.default_joint_pos, subset=joints)
    },
    rewards={
        "track_lin_vel_xy_exp": mdp2.Reward(
            mdp.track_lin_vel_xy_exp, inputs=velocity_tracking, params={"std": 0.5}, weight=1.0
        ),
        "track_ang_vel_z_exp": mdp2.Reward(
            mdp.track_ang_vel_z_exp, inputs=velocity_tracking, params={"std": 0.5}, weight=0.5
        ),
        "lin_vel_z_l2": mdp2.Reward(mdp.lin_vel_z_l2, inputs=root_state, weight=-2.0),
        "ang_vel_xy_l2": mdp2.Reward(mdp.ang_vel_xy_l2, inputs=root_state, weight=-0.05),
        "dof_torques_l2": mdp2.Reward(
            mdp.joint_torques_l2, inputs={"applied_effort": robot.applied_effort, "joint_ids": joints}, weight=-2.5e-5
        ),
        "dof_acc_l2": mdp2.Reward(
            mdp.joint_acc_l2, inputs={"joint_acc": robot.joint_acc, "joint_ids": joints}, weight=-2.5e-7
        ),
        "action_rate_l2": mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.01),
        "feet_air_time": mdp2.Reward(
            mdp.feet_air_time,
            inputs={
                "current_contact_time": contact_forces.current_contact_time,
                "last_air_time": contact_forces.last_air_time,
                "command": mdp2.commands.base_velocity,
                "body_ids": contact_forces.bodies(".*FOOT"),
            },
            params={"threshold": 0.5, "step_dt": mdp2.step_dt},
            weight=0.5,
        ),
        "undesired_contacts": mdp2.Reward(
            mdp.undesired_contacts,
            inputs={
                "net_normal_forces_w_history": contact_forces.net_normal_forces_w_history,
                "body_ids": contact_forces.bodies(".*THIGH"),
            },
            params={"threshold": 1.0},
            weight=-1.0,
        ),
        "flat_orientation_l2": mdp2.Reward(
            mdp.flat_orientation_l2,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "gravity_w": scene.gravity_w},
            weight=-5.0,
        ),
    },
)
"""The MDP of the ANYmal C task."""

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = _FLAT_DEFAULTS.sim.physics.newton_mjwarp
_ANYMAL_C_MJWARP = replace(
    _FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=120, nconmax=15, cone="elliptic", impratio=100.0)
)

# Under physics=newton_nerd, a neural model of the robot steps it, as in the MDP1 task: one model step per control step.
_ANYMAL_C_NERD = replace(
    _FLAT_MJWARP,
    solver_cfg=NeRDSolverCfg(
        checkpoint="logs/neural/anymal_c_flat/flashnerd.pt", articulation="{ENV_REGEX_NS}/Robot", precision="fp16"
    ),
    num_substeps=1,
    # Keep contact sensors active when predicted feet hover just above the ground.
    default_shape_cfg=replace(_FLAT_MJWARP.default_shape_cfg, margin=0.002),
)


@configclass
class AnymalCFlatPhysicsCfg(FlatVelocityPhysicsCfg):
    """Newton physics presets of the ANYmal C task, with its neural model."""

    newton_mjwarp: NewtonCfg = _ANYMAL_C_MJWARP
    newton_nerd: NewtonCfg = _ANYMAL_C_NERD
    default: NewtonCfg = _ANYMAL_C_MJWARP


_ROBOT = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot")
_LEGS = _ROBOT.actuators["legs"]
# The joint targets pass straight on to the model. The gains [N*m/rad, N*m*s/rad] only estimate the joint efforts that
# the torque penalty reads.
_NERD_ROBOT = replace(
    _ROBOT,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=_LEGS.joint_names_expr,
            stiffness=75.0,
            damping=4.0,
            actuator_effort_limit=_LEGS.actuator_effort_limit,
            actuator_velocity_limit=_LEGS.actuator_velocity_limit,
        )
    },
)

# The joint targets [rad] stay within the range that the model was recorded on, whatever sets the actions. The model
# carries the friction it was recorded with and stands for the nominal robot, so the startup events that set friction,
# mass and center of mass are off.
NERD_TASK = replace(
    TASK,
    actions={
        "joint_pos": replace(
            TASK.actions["joint_pos"],
            clip={
                joint: (angle - ANYMAL_C_NERD_TARGET_REACH, angle + ANYMAL_C_NERD_TARGET_REACH)
                for joint, angle in _ROBOT.init_state.joint_pos.items()
            },
        )
    },
    events={**TASK.events, "physics_material": None, "add_base_mass": None, "base_com": None},
)
"""The MDP of the ANYmal C task under its neural model."""


@configclass
class AnymalCFlatMDP2EnvCfg(FlatVelocityEnvCfg):
    """Flat-ground velocity tracking with ANYmal C.

    ``physics=newton_nerd`` steps the robot with a neural model instead of a solver, with the changes of the MDP1
    task's preset: one 20 ms physics step per control step, joint targets passed on to the model and clipped to the
    recorded range, and no startup randomization of the robot.
    """

    decimation: int = preset(default=4, newton_nerd=1)
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim,
        dt=preset(default=_FLAT_DEFAULTS.sim.dt, newton_nerd=0.02),
        render_interval=preset(default=_FLAT_DEFAULTS.sim.render_interval, newton_nerd=1),
        physics=AnymalCFlatPhysicsCfg(),
    )
    scene: MySceneCfg = replace(FLAT_TERRAIN_SCENE, robot=preset(default=_ROBOT, newton_nerd=_NERD_ROBOT))
    task: mdp2.TaskCfg = preset(default=TASK, newton_nerd=NERD_TASK)
