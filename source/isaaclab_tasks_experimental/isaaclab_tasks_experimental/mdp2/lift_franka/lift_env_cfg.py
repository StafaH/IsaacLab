# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka lift: grasp an object from a table, or from an aligned pre-grasp, and carry it to a commanded position.

MDP1's ``Isaac-Lift-Franka``, with the terms of the Kuka Allegro lift and the Franka-specific ones of :mod:`.mdp`.
"""

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import clone, configclass, replace

from isaaclab_tasks.core.lift.config.franka.franka_env_cfg import FRANKA_PANDA_LIFT_CFG, GRASPABLE_OBJECT_PREGRASPS

from ..lift_kuka_allegro import mdp as lift
from ..lift_kuka_allegro.clearance import mesh_clearance, slab_clearance
from ..lift_kuka_allegro.lift_env_cfg import KukaAllegroLiftPhysicsCfg
from . import mdp as franka

SIM_DT = 1 / 120
DECIMATION = 4  # 30 Hz control
HAND_DAMPING = FRANKA_PANDA_LIFT_CFG.actuators["panda_hand"].damping
HAND_STIFFNESS = FRANKA_PANDA_LIFT_CFG.actuators["panda_hand"].stiffness

robot = mdp2.Entity("robot")
target = mdp2.Entity("object")
finger_contacts = mdp2.Entity("finger_contacts")
scene = mdp2.Entity("scene")
joints = robot.joints(".*")
arm_joints = robot.joints("panda_joint.*")
gripper_joints = robot.joints("panda_finger_joint.*")
fingers = robot.bodies(".*finger")
# The left finger plays the thumb of the finger-contact terms.
thumb = finger_contacts.bodies("panda_leftfinger")
other_fingers = finger_contacts.bodies("panda_rightfinger")

GOAL_RANGE = ((0.3, 0.7), (-0.25, 0.25), (0.55, 0.95))
"""Ranges of the commanded object position x, y, and z in the robot's root frame [m]: the base is turned by 180 degrees
about z, so the table lies at positive x."""

grasp = {"thumb_force": mdp2.quantities.thumb_force, "finger_force": mdp2.quantities.finger_force}
goal = {"goal_error": mdp2.quantities.goal_error, **grasp}
robot_state = {"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel}
object_state = {"object_pose_w": target.root_link_pose_w, "object_vel_w": target.root_com_vel_w}
joint_limits = {
    "default_joint_pos": robot.default_joint_pos,
    "default_joint_vel": robot.default_joint_vel,
    "soft_joint_pos_limits": robot.soft_joint_pos_limits,
    "soft_joint_vel_limits": robot.soft_joint_vel_limits,
}

# The curriculum's progress in [0, 1]: observation noise grows from zero with it, and bounds and gravity move with it.
progress = mdp2.term_state("events.adr", "progress")
# The same mean difficulty without the 10 % threshold, which MDP1's motion penalties interpolate by.
penalty_progress = mdp2.term_state("events.penalty_curriculum", "progress")


def noise(bound: float) -> mdp2.UniformNoise:
    """Return noise in ``[-bound, bound]`` at full curriculum progress, and none before the curriculum starts."""
    return mdp2.UniformNoise(-bound, bound, scale=progress)


def _robot_cfg() -> ArticulationCfg:
    """MDP1's lift Franka on MuJoCo physics, turned by 180 degrees about z, with contact reporting."""
    cfg = replace(FRANKA_PANDA_LIFT_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    cfg.spawn.variants["Physics"] = "mujoco"
    cfg.spawn.activate_contact_sensors = True
    cfg.init_state.rot = (0.0, 0.0, 1.0, 0.0)
    return cfg


@configclass
class FrankaLiftSceneCfg(InteractiveSceneCfg):
    """A Franka arm next to a table with one of 8 objects it has a pre-grasp for, and object contacts on the fingers."""

    robot: ArticulationCfg = _robot_cfg()
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.MultiAssetSpawnerCfg(
            assets_cfg=[clone(shape) for shape, _, _ in GRASPABLE_OBJECT_PREGRASPS],
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=0, disable_gravity=False
            ),
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(),
                sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
            ],
            mass_props=sim_utils.MassCfg(mass=0.2),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, 0.1, 0.35)),
    )
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 1.5, 0.04),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.15, 0.15)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, 0.0, 0.235), rot=(0.0, 0.0, 0.0, 1.0)),
    )
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg(color=(1.0, 1.0, 1.0)), collision_group=-1
    )
    # One sensor for both fingers, where MDP1 has one per finger.
    finger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/panda_link0/panda_link1/panda_link2/panda_link3/panda_link4/"
        "panda_link5/panda_link6/panda_link7/panda_hand/panda_(left|right)finger",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=750.0))


RESET_STATE_GENERATOR = mdp2.TaskCfg(
    terminations={
        "object_robot_clearance": mdp2.Termination(
            mesh_clearance,
            inputs={
                "robot": robot,
                "target": target,
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies(".*"),
                "object_pose_w": target.root_link_pose_w,
            },
            params={"min_clearance": 0.0},
        ),
        "robot_table_clearance": mdp2.Termination(
            slab_clearance,
            inputs={
                "robot": robot,
                "target": target,
                "body_link_pose_w": robot.body_link_pose_w,
                # The ground-mounted base is left out; all other arm and gripper colliders are checked.
                "body_ids": robot.bodies("panda_link[1-7]", "panda_hand", ".*finger"),
                "object_pose_w": target.root_link_pose_w,
                "env_origins": scene.env_origins,
            },
            params={
                "obstacle_slabs": (((-0.95, -0.15), (-0.75, 0.75), 0.255), (None, None, 0.0)),
                "min_clearance": 0.02,
            },
        ),
    },
    events={
        "reset_robot_joints": mdp2.Event(
            mdp.reset_joints_by_offset,
            inputs={**joint_limits, "joint_ids": arm_joints},
            outputs=robot_state,
            params={"position_range": (-0.5, 0.5), "velocity_range": (0.0, 0.0)},
        ),
        "reset_robot_wrist_joint": mdp2.Event(
            mdp.reset_joints_by_offset,
            inputs={**joint_limits, "joint_ids": robot.joints("panda_joint7")},
            outputs=robot_state,
            params={"position_range": (-3.0, 3.0), "velocity_range": (0.0, 0.0)},
        ),
        "reset_object": mdp2.Event(
            mdp.reset_root_state_uniform,
            inputs={
                "default_root_pose": target.default_root_pose,
                "default_root_vel": target.default_root_vel,
                "env_origins": scene.env_origins,
            },
            outputs={"root_link_pose_w": target.root_link_pose_w, "root_com_vel_w": target.root_com_vel_w},
            params={
                "pose_range": ((-0.2, 0.2), (-0.2, 0.2), (0.0, 0.4), (-3.14, 3.14), (-3.14, 3.14), (-3.14, 3.14)),
                "velocity_range": ((0.0, 0.0),) * 6,
            },
        ),
        # The coupled finger pair shares one draw.
        "reset_gripper_width": mdp2.Event(
            franka.reset_joints_shared_offset,
            inputs={
                "default_joint_pos": robot.default_joint_pos,
                "soft_joint_pos_limits": robot.soft_joint_pos_limits,
                "joint_ids": gripper_joints,
            },
            outputs=robot_state,
            params={"position_range": (-0.04, 0.0)},
        ),
        # Three quarters of the generated states start in the aligned pre-grasp of their object, after the gripper-width
        # reset, whose opening it overwrites.
        "reset_object_to_target": mdp2.Event(
            franka.reset_to_grasp,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": robot.bodies("panda_hand"),
                "gripper_ids": gripper_joints,
            },
            outputs={**object_state, **robot_state},
            params={
                "position_range": ((-0.002, 0.002), (-0.002, 0.002), (0.1, 0.1)),
                "probability": 0.75,
                "grasps": GRASPABLE_OBJECT_PREGRASPS,
            },
        ),
    },
)
"""The task that generates reset states: how they are drawn and which are rejected.

Without a ``descriptor`` group, the reset states are kept as harvested: MDP1's Franka lift turns its farthest-point
thinning off, which discards valid near-grasp starts.
"""

TASK = mdp2.TaskCfg(
    actions={
        # Targets relative to the current joint positions, re-based before every physics step as in MDP1.
        "action": mdp2.DirectAction(robot.joint_pos_target, scale=0.1, offset=robot.joint_pos),
    },
    commands={
        "object_pose": mdp2.Command(
            mdp.uniform_pose_command,
            resampling_time_range=(4.0, 6.0),
            params={
                "pose_range": (*GOAL_RANGE, (-3.14, 3.14), (-3.14, 3.14), (0.0, 0.0)),
                "make_quat_unique": False,
            },
        ),
    },
    quantities={
        "thumb_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": finger_contacts.normal_force_matrix_w, "body_ids": thumb},
        ),
        "finger_force": mdp2.Quantity(
            lift.max_contact_force,
            inputs={"normal_force_matrix_w": finger_contacts.normal_force_matrix_w, "body_ids": other_fingers},
        ),
        "goal_error": mdp2.Quantity(
            lift.goal_error,
            inputs={
                "command": mdp2.commands.object_pose,
                "root_link_pose_w": robot.root_link_pose_w,
                "object_pose_w": target.root_link_pose_w,
            },
        ),
        "success": mdp2.Quantity(
            lift.succeeded, inputs=goal, params={"distance": 0.05, "contact_threshold": 0.01}, record=True
        ),
        "abnormal_robot": mdp2.Quantity(
            franka.abnormal_robot_state,
            inputs={"joint_vel": robot.joint_vel, "joint_ids": arm_joints},
            params={"limit_scale": 2.0},
        ),
        "action_rate": mdp2.Quantity(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}),
        "joint_vel": mdp2.Quantity(mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}),
        "adr_progress": mdp2.Quantity(mdp.value, inputs={"value": progress}, record=True),
    },
    observations={
        "policy": {
            "object_quat_b": mdp2.Observation(
                lift.object_quat_b,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "object_pose_w": target.root_link_pose_w},
                noise=noise(0.03),
                history_length=5,
            ),
            "target_object_pose_b": mdp2.Observation(
                mdp.generated_commands, inputs={"command": mdp2.commands.object_pose}, history_length=5
            ),
            "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}, history_length=5),
        },
        "proprio": {
            "joint_pos": mdp2.Observation(
                mdp.joint_pos,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": joints},
                noise=noise(0.1),
                history_length=5,
            ),
            "joint_vel": mdp2.Observation(
                mdp.joint_vel,
                inputs={"joint_vel": robot.joint_vel, "joint_ids": joints},
                noise=noise(0.2),
                history_length=5,
            ),
            "hand_tips_state_b": mdp2.Observation(
                lift.body_state_b,
                inputs={
                    "body_link_pose_w": robot.body_link_pose_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": fingers,
                },
                noise=noise(0.01),
                clip=(-2.0, 2.0),
                history_length=5,
            ),
            "contact": mdp2.Observation(
                lift.fingers_contact_force_b,
                inputs={
                    "normal_force_matrix_w": finger_contacts.normal_force_matrix_w,
                    "root_link_pose_w": robot.root_link_pose_w,
                    "body_ids": finger_contacts.bodies(".*"),
                },
                clip=(-20.0, 20.0),
                history_length=5,
            ),
        },
        "perception": {
            "object_point_cloud": mdp2.Observation(
                lift.object_point_cloud_b,
                inputs={"root_link_pose_w": robot.root_link_pose_w, "object_pose_w": target.root_link_pose_w},
                params={"num_points": 64},
                noise=noise(0.01),
                clip=(-2.0, 2.0),
                history_length=5,
            ),
        },
    },
    rewards={
        "action_l2": mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-0.01),
        "fingers_to_object": mdp2.Reward(
            lift.object_ee_distance,
            inputs={
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": fingers,
                "object_pose_w": target.root_link_pose_w,
                **grasp,
            },
            params={"std": 0.4, "contact_threshold": 1.0},
            weight=0.05,
        ),
        "position_tracking": mdp2.Reward(
            lift.position_command_progress,
            inputs={"command": mdp2.commands.object_pose, **goal},
            params={"min_improvement": 0.0025, "contact_threshold": 0.1},
            weight=5.0,
        ),
        "success": mdp2.Reward(
            lift.success_reward, inputs=goal, params={"pos_std": 0.05, "contact_threshold": 0.01}, weight=10.0
        ),
        "early_termination": mdp2.Reward(mdp.value, inputs={"value": mdp2.quantities.abnormal_robot}, weight=-50.0),
        # The motion penalties grow from -1e-4 to -0.1 with the curriculum, as the grasps get harder.
        "action_rate": mdp2.Reward(
            franka.scheduled_penalty,
            inputs={"value": mdp2.quantities.action_rate, "progress": penalty_progress},
            params={"initial_weight": -1e-4, "final_weight": -1e-1},
        ),
        "joint_vel": mdp2.Reward(
            franka.scheduled_penalty,
            inputs={"value": mdp2.quantities.joint_vel, "progress": penalty_progress},
            params={"initial_weight": -1e-4, "final_weight": -1e-1},
        ),
        "good_finger_contact": mdp2.Reward(lift.contacts, inputs=grasp, params={"threshold": 0.01}, weight=0.75),
        "contact_count": mdp2.Reward(
            lift.contact_count,
            inputs={
                "normal_force_matrix_w": finger_contacts.normal_force_matrix_w,
                "body_ids": finger_contacts.bodies(".*"),
            },
            params={"threshold": 0.01},
            weight=0.1,
        ),
    },
    terminations={
        "time_out": mdp2.TimeLimit(episode_length_s=12.0),
        "object_out_of_bound": mdp2.Termination(
            lift.out_of_bound,
            inputs={
                "object_pose_w": target.root_link_pose_w,
                "object_vel_w": target.root_com_vel_w,
                "env_origins": scene.env_origins,
                "progress": progress,
            },
            # The curriculum lowers the floor from above the table to the ground.
            params={
                "in_bound_range": ((-1.5, 0.5), (-2.0, 2.0), (0.3, 2.0)),
                "final_in_bound_range": ((-1.5, 0.5), (-2.0, 2.0), (0.0, 2.0)),
            },
        ),
        "abnormal_robot": mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.abnormal_robot}),
    },
    events={
        # Newton has one friction coefficient, so the dynamic friction and MDP1's buckets do not apply.
        "robot_physics_material": mdp2.Event(
            mdp.randomize_rigid_body_material,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "body_ids": robot.bodies(".*")},
            params={"friction_range": (0.5, 1.0), "restitution_range": (0.0, 0.0)},
        ),
        "object_physics_material": mdp2.Event(
            mdp.randomize_rigid_body_material,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": target, "body_ids": target.bodies(".*")},
            params={"friction_range": (0.5, 1.0), "restitution_range": (0.0, 0.0)},
        ),
        "object_physics_inertia": mdp2.Event(
            mdp.randomize_rigid_body_inertia,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": target, "body_ids": target.bodies(".*")},
            params={"inertia_distribution_params": (0.01, 0.01), "operation": "add", "diagonal_only": True},
        ),
        # Off the fingers: the closing-speed event owns their damping, and this scale on top cancels the grip force.
        "joint_stiffness_and_damping": mdp2.Event(
            mdp.randomize_actuator_gains,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": arm_joints},
            params={
                "stiffness_distribution_params": (0.5, 2.0),
                "damping_distribution_params": (0.5, 2.0),
                "operation": "scale",
            },
        ),
        "joint_friction": mdp2.Event(
            mdp.randomize_joint_parameters,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": joints},
            params={"friction_distribution_params": (0.0, 5.0), "operation": "scale"},
        ),
        "object_scale_mass": mdp2.Event(
            mdp.randomize_rigid_body_mass,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": target, "body_ids": target.bodies(".*")},
            params={"mass_distribution_params": (0.2, 2.5), "operation": "scale"},
        ),
        # The closing speed is kp * action_scale / kd: added damping slows it from 0.2 to 0.01 m/s. On the driven
        # finger only, since damping on the passive mimic joint drags the pair asymmetrically.
        "gripper_closing_speed": mdp2.Event(
            mdp.randomize_actuator_gains,
            mode=mdp2.EventMode.STARTUP,
            inputs={"asset": robot, "joint_ids": robot.joints("panda_finger_joint1")},
            params={
                "damping_distribution_params": (0.0, HAND_STIFFNESS * 0.1 / 0.01 - HAND_DAMPING),
                "operation": "add",
            },
        ),
        # Promoted on success: observation noise, the object's floor, and gravity move with the progress.
        "adr": mdp2.Event(
            mdp.difficulty_scheduler,
            inputs={"succeeded": mdp2.quantities.success},
            params={"min_difficulty": 0, "max_difficulty": 10},
        ),
        # The same difficulty, whose progress the motion penalties follow from the start, as MDP1's do.
        "penalty_curriculum": mdp2.Event(
            mdp.difficulty_scheduler,
            inputs={"succeeded": mdp2.quantities.success},
            params={"min_difficulty": 0, "max_difficulty": 10, "min_progress": 0.0},
        ),
        # Starting without gravity makes learning smoother and removes the need for a lifting reward.
        "variable_gravity": mdp2.Event(
            lift.curriculum_gravity,
            inputs={"progress": progress},
            outputs={"gravity_w": scene.gravity_w},
            params={"initial_gravity": (0.0, 0.0, 0.0), "final_gravity": (0.0, 0.0, -9.81)},
        ),
        # Reset to the valid reset states that the policy solves about half the time. As in MDP1, the worlds that
        # spawned the same object share 1024 reset states, and share their success statistics.
        "reset": mdp2.Event(
            mdp.reset_to_states,
            inputs={
                "succeeded": mdp2.quantities.success,
                "terminated": mdp2.terminated,
                "time_out": mdp2.time_out,
                "env_origins": scene.env_origins,
            },
            outputs={**robot_state, **object_state},
            params={
                # A world per object, as in small test runs, needs a roll per state.
                "source": mdp.FromTask(RESET_STATE_GENERATOR, num_states=1024, max_rolls=20000),
                "groups": mdp.prototype_groups,
                "sampler": ResetStateSamplerCfg(
                    history_length=10,
                    scores=[BetaSamplingScoreCfg(target=0.5, kappa=1.0, weight=0.5)],
                    uniform_weight=1e-2,
                ),
            },
        ),
    },
)
"""The MDP of the task."""


@configclass
class FrankaLiftEnvCfg(MDP2RLEnvCfg):
    """Configuration of the Franka lift environment."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=SIM_DT, render_interval=DECIMATION, physics=KukaAllegroLiftPhysicsCfg()
    )
    scene: FrankaLiftSceneCfg = FrankaLiftSceneCfg(num_envs=4096, env_spacing=3)
    task: mdp2.TaskCfg = TASK
    decimation: int = DECIMATION

    def play_mode(self):
        """Start the curricula at their end, as the MDP1 lift does, so that a trained policy plays with gravity."""
        super().play_mode()
        events = dict(self.task.events)
        for name in ("adr", "penalty_curriculum"):
            curriculum = events[name]
            params = {
                **curriculum.params,
                "init_difficulty": curriculum.params["max_difficulty"],
                "promotion_only": True,
            }
            events[name] = replace(curriculum, params=params)
        # As MDP1, a few reset states: they only supply the few worlds that play.
        reset = events["reset"]
        source = replace(reset.params["source"], num_states=32)
        events["reset"] = replace(reset, params={**reset.params, "source": source})
        # Play at the datasheet gripper speed: without the randomization, the hand damping caps closing at the real
        # hand's 0.2 m/s.
        del events["gripper_closing_speed"]
        self.task = replace(self.task, events=events)
