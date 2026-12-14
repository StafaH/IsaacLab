# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stack three 80 mm cubes with the Kuka Allegro hand."""

import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2.eager import TermContext
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg

from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.utils import PresetCfg

from isaaclab_tasks_experimental.mdp2.lift.config.kuka_allegro.kuka_allegro_env_cfg import KukaAllegroLiftSceneCfg
from isaaclab_tasks_experimental.mdp2.lift.lift_env_cfg import DECIMATION, LIFT_TASK, SIM_DT, LiftPhysicsCfg

from ... import mdp as stack
from ... import reset
from ..franka.franka_env_cfg import (
    CUBES,
    POSES,
    STACK,
    VELOCITIES,
    FrankaStackEnvCfg,
    FrankaStackSceneCfg,
    hold,
    on_cube,
    on_table,
    reset_bank,
    robot,
    scene,
)
from ..franka.franka_env_cfg import (
    TASK as FRANKA_TASK,
)

SIZE = 0.08
PALM_TO_CUBE = (0.0669181, -0.0325942, 0.1014142)
CUBE_IN_PALM = (0.0569161, -0.7048125, -0.0569161, 0.7048125)

# The calibrated index/thumb pinch. Middle and ring use the same tucked default in both postures.
OPEN = (0.43956, 0.78419, 0.89264, 0.41537, 1.55075, 0.27815, 0.30009, 0.56973)
GRASP = (0.35525, 0.77117, 0.91405, 0.43980, 1.55075, 0.25826, 0.28457, 0.63489)
PRELOAD = (0.34682, 0.76987, 0.91619, 0.44225, 1.55075, 0.25627, 0.28302, 0.64141)
PREGRASP = (-0.08533, -0.48201, 0.23100, 2.05557, -0.18292, -0.62294, 2.62545)
PREPLACE = (-0.12911, -0.31703, 0.27674, 2.01871, -0.11646, -0.82014, 2.56989)
TOP_PREPLACE = (-0.15544, -0.18251, 0.29636, 1.93771, -0.06149, -1.03035, 2.52376)

joints = robot.joints(".*")
pinch_joints = robot.joints("(index|thumb)_joint_.*")
palm = robot.bodies("palm_link")
hand = robot.bodies("palm_link", "(index|middle|ring|thumb)_biotac_tip")


def posture(arm: tuple[float, ...], pinch: tuple[float, ...]) -> dict[str, float]:
    return {
        **{f"iiwa7_joint_{i}": value for i, value in enumerate(arm, 1)},
        **{
            f"{finger}_joint_{i}": value
            for finger in ("middle", "ring")
            for i, value in enumerate((0.0, 0.9, 1.3, 1.3))
        },
        **{f"index_joint_{i}": value for i, value in enumerate(pinch[:4])},
        **{f"thumb_joint_{i}": value for i, value in enumerate(pinch[4:])},
    }


def _init_posture(ctx: TermContext, *, joint_positions: dict[str, float], **params) -> None:
    names = ctx.entity("joint_ids").joint_names
    values = [joint_positions[names[index]] for index in ctx.inputs["joint_ids"].tolist()]
    ctx.state["positions"].copy_(ctx.state["positions"].new_tensor(values))


@wp.func
def _reset_posture(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    joint_ids: wp.array(dtype=wp.int32),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    positions: wp.array(dtype=float),
    spread: float,
    rng: wp.int32,
) -> None:
    for i in range(joint_ids.shape[0]):
        j = joint_ids[i]
        limits = soft_joint_pos_limits[world, j]
        noise = wp.randf(wp.rand_init(rng, i), -spread, spread)
        joint_pos[world, j] = wp.clamp(positions[i] + noise, limits[0], limits[1])
        joint_vel[world, j] = 0.0


reset_posture = mdp2.Term(
    warp=_reset_posture,
    init=_init_posture,
    state={"positions": mdp2.State(shape=("joint_ids",), persistent=True)},
    random=True,
)


@wp.func
def _place_in_palm(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    object_pose_w: wp.array(dtype=wp.transformf),
    object_vel_w: wp.array(dtype=wp.spatial_vectorf),
    position: wp.vec3f,
    rotation: wp.quatf,
) -> None:
    object_pose_w[world] = body_link_pose_w[world, body_ids[0]] * wp.transformf(position, rotation)
    object_vel_w[world] = wp.spatial_vectorf()


place_in_palm = mdp2.Term(warp=_place_in_palm)


@wp.func
def _lost_grasp(
    world: int,
    body_link_pose_w: wp.array2d(dtype=wp.transformf),
    body_ids: wp.array(dtype=wp.int32),
    object_pose_w: wp.array(dtype=wp.transformf),
    position: wp.vec3f,
) -> bool:
    center = wp.transform_point(body_link_pose_w[world, body_ids[0]], position)
    return wp.length(wp.transform_get_translation(object_pose_w[world]) - center) > 0.025


lost_grasp = mdp2.Term(warp=_lost_grasp)


def large_cube(cfg: RigidObjectCfg) -> RigidObjectCfg:
    return replace(
        cfg,
        spawn=replace(cfg.spawn, size=(SIZE,) * 3),
        init_state=replace(cfg.init_state, pos=(*cfg.init_state.pos[:2], SIZE / 2)),
    )


LIFT_ROBOT = KukaAllegroLiftSceneCfg().robot
LIFT_ACTUATOR = LIFT_ROBOT.actuators["kuka_allegro_actuators"]
STACK_SCENE = FrankaStackSceneCfg()


@configclass
class KukaAllegroStackSceneCfg(FrankaStackSceneCfg):
    """Three cubes on the shared stack table, with the Kuka Lift articulation."""

    robot: ArticulationCfg = replace(
        LIFT_ROBOT,
        spawn=replace(LIFT_ROBOT.spawn, rigid_props=[LIFT_ROBOT.spawn.rigid_props, MujocoRigidBodyCfg(gravcomp=1.0)]),
        init_state=ArticulationCfg.InitialStateCfg(rot=(0.0, 0.0, 1.0, 0.0), joint_pos=posture(PREGRASP, OPEN)),
        actuators={
            "kuka_allegro_actuators": replace(
                LIFT_ACTUATOR,
                stiffness={"iiwa7_joint_.*": 200.0, "(index|middle|ring|thumb)_joint_.*": 20.0},
                damping={
                    **{name: value for name, value in LIFT_ACTUATOR.damping.items() if name.startswith("iiwa")},
                    "(index|middle|ring|thumb)_joint_.*": 0.5,
                },
            ),
        },
    )
    cube_1 = large_cube(STACK_SCENE.cube_1)
    cube_2 = large_cube(STACK_SCENE.cube_2)
    cube_3 = large_cube(STACK_SCENE.cube_3)


@configclass
class KukaAllegroStackPhysicsCfg(PresetCfg):
    """Newton contacts for the articulated hand and its grasped cube."""

    newton_mjwarp = LiftPhysicsCfg().newton_mjwarp
    default = newton_mjwarp


def table_cube(name: str) -> mdp2.Event:
    event = on_table(name)
    y = CUBES[name][1]
    return replace(
        event,
        params={**event.params, "pose_range": ((-0.04, 0.14), (-0.20 - y, 0.20 - y), *event.params["pose_range"][2:])},
    )


def support_cube(name: str) -> mdp2.Event:
    event = on_cube(name, "cube_1")
    return replace(event, params={**event.params, "height": SIZE})


def below_palm(name: str, xy_range: float) -> mdp2.Event:
    entity = CUBES[name][0]
    return mdp2.Event(
        reset.place_under_tool,
        inputs={"body_link_pose_w": robot.body_link_pose_w, "env_origins": scene.env_origins, "body_ids": palm},
        outputs={"object_pose_w": entity.root_link_pose_w, "object_vel_w": entity.root_com_vel_w},
        params={
            "tool_offset": PALM_TO_CUBE,
            "height": SIZE / 2,
            "xy_range": xy_range,
            "yaw_range": 0.1,
            "yaw_reference": CUBE_IN_PALM,
        },
    )


def stage(arm: tuple[float, ...], *, held: str | None = None, **placements: mdp2.Event) -> mdp2.TaskCfg:
    palm_inputs = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": palm}
    events = {
        "posture": mdp2.Event(
            reset_posture,
            inputs={"joint_ids": joints, "soft_joint_pos_limits": robot.soft_joint_pos_limits},
            outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
            params={"joint_positions": posture(arm, GRASP if held else OPEN), "spread": 0.0 if held else 0.025},
        ),
        **placements,
        "hold": hold(joints),
    }
    grasp_check = None
    if held is not None:
        entity = CUBES[held][0]
        events["held_cube"] = mdp2.Event(
            place_in_palm,
            inputs=palm_inputs,
            outputs={"object_pose_w": entity.root_link_pose_w, "object_vel_w": entity.root_com_vel_w},
            params={"position": PALM_TO_CUBE, "rotation": CUBE_IN_PALM},
        )
        events["preload"] = mdp2.Event(
            reset_posture,
            inputs={"joint_ids": pinch_joints, "soft_joint_pos_limits": robot.soft_joint_pos_limits},
            outputs={"joint_pos": robot.joint_pos_target, "joint_vel": robot.joint_vel},
            params={"joint_positions": posture(arm, PRELOAD), "spread": 0.0},
        )
        grasp_check = mdp2.Termination(
            lost_grasp,
            inputs={**palm_inputs, "object_pose_w": entity.root_link_pose_w},
            params={"position": PALM_TO_CUBE},
        )
    return mdp2.TaskCfg(
        events=events,
        terminations={
            "crowded": mdp2.Termination(reset.cubes_crowded, inputs=POSES, params={"min_distance": 0.12, "size": SIZE}),
            "lost_grasp": grasp_check,
            "moving": mdp2.Termination(
                reset.moving,
                inputs={**VELOCITIES, "joint_vel": robot.joint_vel, "episode_length": mdp2.episode_length},
                params={"max_speed": 0.04, "max_joint_speed": 0.5 if held else 0.1, "after_steps": 7},
            ),
        },
    )


GENERATORS = {
    "table": stage(PREGRASP, **{name: table_cube(name) for name in CUBES}),
    "approach_2": stage(
        PREGRASP, cube_1=table_cube("cube_1"), cube_2=below_palm("cube_2", 0.025), cube_3=table_cube("cube_3")
    ),
    "place_2": stage(PREPLACE, held="cube_2", cube_1=below_palm("cube_1", 0.012), cube_3=table_cube("cube_3")),
    "approach_3": stage(
        PREGRASP, cube_1=table_cube("cube_1"), cube_2=support_cube("cube_2"), cube_3=below_palm("cube_3", 0.025)
    ),
    "place_3": stage(TOP_PREPLACE, held="cube_3", cube_1=below_palm("cube_1", 0.012), cube_2=support_cube("cube_2")),
}

STACK_POLICY = FRANKA_TASK.observations["policy"]
TASK = replace(
    FRANKA_TASK,
    actions=LIFT_TASK.actions,
    quantities={
        "placed": replace(
            FRANKA_TASK.quantities["placed"], params={"size": SIZE, "xy_tolerance": 0.025, "z_tolerance": 0.012}
        ),
        "tower": mdp2.Quantity(
            stack.tower_clear_of_hand,
            inputs={
                **POSES,
                **VELOCITIES,
                "env_origins": scene.env_origins,
                "placed": mdp2.quantities.placed,
                "body_link_pose_w": robot.body_link_pose_w,
                "body_ids": hand,
            },
            params={"size": SIZE, "max_speed": 0.05, "clearance": 0.01},
        ),
        "abnormal_robot": replace(
            FRANKA_TASK.quantities["abnormal_robot"],
            inputs={"joint_vel": robot.joint_vel, "joint_vel_limits": robot.soft_joint_vel_limits, "joint_ids": joints},
        ),
    },
    observations={
        "policy": {
            **{
                name: obs
                for name, obs in STACK_POLICY.items()
                if name not in ("gripper", "hand_pose_b", "tool_to_next")
            },
            "joint_pos": replace(STACK_POLICY["joint_pos"], inputs={"joint_pos": robot.joint_pos, "joint_ids": joints}),
            "joint_vel": replace(STACK_POLICY["joint_vel"], inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}),
            "hand_pose_b": replace(
                STACK_POLICY["hand_pose_b"], inputs={**STACK_POLICY["hand_pose_b"].inputs, "body_ids": hand}
            ),
            "tool_to_next": replace(
                STACK_POLICY["tool_to_next"],
                inputs={"body_link_pose_w": robot.body_link_pose_w, **STACK, "body_ids": palm},
                params={**STACK_POLICY["tool_to_next"].params, "tool_offset": PALM_TO_CUBE},
            ),
        },
    },
    rewards={
        **FRANKA_TASK.rewards,
        "joint_vel": replace(
            FRANKA_TASK.rewards["joint_vel"], inputs={"joint_vel": robot.joint_vel, "joint_ids": joints}
        ),
    },
    events={"reset": reset_bank(GENERATORS, num_states=128)},
)


@configclass
class KukaAllegroStackEnvCfg(FrankaStackEnvCfg):
    """State-based three-cube stack using all Kuka Allegro joints and a native reset bank."""

    scene: KukaAllegroStackSceneCfg = KukaAllegroStackSceneCfg(num_envs=4096, env_spacing=3.0)
    sim = replace(FrankaStackEnvCfg().sim, dt=SIM_DT, render_interval=DECIMATION, physics=KukaAllegroStackPhysicsCfg())
    decimation: int = DECIMATION
    task: mdp2.TaskCfg = TASK
