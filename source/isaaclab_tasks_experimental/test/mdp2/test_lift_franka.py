# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the MDP2 Franka lift task on Newton: the terms that the Kuka Allegro lift does not have."""

import dataclasses
from collections.abc import Iterator

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_tasks_experimental.mdp2.lift_franka.lift_env_cfg import (
    GRASPABLE_OBJECT_PREGRASPS,
    RESET_STATE_GENERATOR,
    FrankaLiftEnvCfg,
    KukaAllegroLiftPhysicsCfg,
)

from isaaclab.utils import math as math_utils
from isaaclab.utils.warp import ProxyArray

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

NUM_ENVS = 16  # Two worlds per object
FINGERS = ("panda_leftfinger", "panda_rightfinger")


@pytest.fixture(scope="module")
def env() -> Iterator[MDP2RLEnv]:
    cfg = FrankaLiftEnvCfg()
    cfg.sim.physics = KukaAllegroLiftPhysicsCfg().newton_mjwarp
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = NUM_ENVS
    cfg.seed = 0
    params = cfg.task.events["reset"].params
    params["source"] = dataclasses.replace(params["source"], num_states=16)
    env = MDP2RLEnv(cfg)
    try:
        env.reset()
        yield env
    finally:
        env.close()


def in_hand(env: MDP2RLEnv, position_w: torch.Tensor) -> torch.Tensor:
    """Return positions ``(num_worlds, 3)`` in the hand's frame."""
    robot = env.scene["robot"]
    hand = robot.data.body_link_pose_w.torch[:, robot.body_names.index("panda_hand")]
    return math_utils.subtract_frame_transforms(hand[:, :3], hand[:, 3:7], position_w)[0]


def object_in_hand(env: MDP2RLEnv) -> torch.Tensor:
    """Return the object's position in the hand's frame, ``(num_worlds, 3)``."""
    return in_hand(env, env.scene["object"].data.root_link_pose_w.torch[:, :3])


def test_reset_states_start_in_pregrasps_between_the_fingers(env: MDP2RLEnv):
    """Most reset states of every object are aligned pre-grasps, with the gripper open to the object's opening, and
    the other starts open it at random; both fingers of the coupled pair have the same width in every start. A
    pre-grasp start holds the object between the finger pads."""
    robot = env.scene["robot"]
    reset_states = mdp2.mdp.get_reset_states(env.state)
    fingers = robot.find_joints("panda_finger_joint.*")[0]
    fingers_pos = reset_states.states["joint_pos"][..., fingers]
    torch.testing.assert_close(fingers_pos[..., 0], fingers_pos[..., 1])
    openings = fingers_pos.new_tensor([opening for _, opening, _ in GRASPABLE_OBJECT_PREGRASPS])
    pregrasp_share = ((fingers_pos[..., :1] - openings).abs() < 1e-6).any(-1).float().mean(-1)
    assert ((pregrasp_share > 0.4) & (pregrasp_share < 1.0)).all(), pregrasp_share

    start = object_in_hand(env)
    pregrasp = (start - start.new_tensor([0.0, 0.0, 0.1])).abs().amax(-1) < 0.005
    assert pregrasp.any()

    # The object sits between the fingers, which do not penetrate it: it stays in place while the gripper holds still.
    bodies = env.scene["robot"].data.body_link_pose_w.torch
    left, right = (in_hand(env, bodies[:, env.scene["robot"].body_names.index(name), :3]) for name in FINGERS)
    assert ((right[:, 1] < start[:, 1]) & (start[:, 1] < left[:, 1]))[pregrasp].all()
    env.step(torch.zeros(NUM_ENVS, env.mdp.action_dim, device=env.device))
    assert ((object_in_hand(env) - start).norm(dim=-1) < 0.005)[pregrasp].all()


def test_new_terms_agree_across_backends_and_with_mdp1(env: MDP2RLEnv):
    """The abnormal-state quantity and the scheduled motion penalties agree on both backends, and follow MDP1: the
    penalties' weights move with the mean difficulty below the 10 % threshold of the other curriculum terms, and the
    termination fires above twice the solver's speed limits."""
    robot = env.scene["robot"]
    limits = robot.data.joint_vel_limits.torch.clone()
    speeds = limits * torch.linspace(-2.5, 2.5, NUM_ENVS, device=env.device)[:, None]
    robot.write_joint_velocity_to_sim_index(velocity=speeds)
    env.scene.update(dt=0.0)
    actions = env.state.arrays[mdp2.last_action].torch
    actions.copy_(torch.rand_like(actions))

    results = {}
    for backend in ("torch", "warp"):
        builder = mdp2.MDPBuilder(env.scene_data.schema)
        builder.add_task(env.cfg.task)
        mdp = builder.finalize(device=env.device, backend=backend, diagnostics=True)
        state, transition = mdp.state(env.scene_data), mdp.transition()
        for name, cache in env.state.caches.items():  # in place: the hooks' arguments hold these dicts
            if name in state.caches:
                state.caches[name].update(cache)
        for op in mdp.term_ops:  # the environment's term state, such as the speed limits that startup stored
            for name in op.state:
                key = mdp2.term_state(op.name, name)
                state.arrays[key].torch.copy_(env.state.arrays[key].torch)
        state.arrays[mdp2.last_action].torch.copy_(actions)
        state.arrays[mdp2.term_state("events.penalty_curriculum", "progress")].torch.fill_(0.05)
        mdp2.evaluate(mdp, state, transition)
        names = [op.name for op in mdp.ops[mdp2.Phase.REWARDS]]
        rewards = transition.reward_terms.torch
        results[backend] = {
            "abnormal": state.arrays[mdp2.quantities.abnormal_robot].torch.clone(),
            "action_rate": rewards[:, names.index("rewards.action_rate")].clone(),
            "joint_vel": rewards[:, names.index("rewards.joint_vel")].clone(),
        }
    for name, value in results["warp"].items():
        torch.testing.assert_close(results["torch"][name], value, msg=lambda message, name=name: f"{name}: {message}")

    arm = slice(0, 7)
    expected_abnormal = (speeds[:, arm].abs() > 2.0 * limits[:, arm]).any(-1).float()
    assert 0 < expected_abnormal.sum() < NUM_ENVS
    torch.testing.assert_close(results["warp"]["abnormal"], expected_abnormal)

    weight = -1e-4 + 0.05 * (-1e-1 + 1e-4)
    torch.testing.assert_close(
        results["warp"]["action_rate"], weight * actions.square().sum(-1) * env.step_dt, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        results["warp"]["joint_vel"],
        weight * robot.data.joint_vel.torch.square().sum(-1) * env.step_dt,
        rtol=1e-5,
        atol=1e-6,
    )


def test_clearance_rejects_fingers_closed_on_the_object(env: MDP2RLEnv):
    """The generator's clearance check sees the finger colliders: closing the gripper of accepted pre-grasps through
    the object rejects them."""
    event = RESET_STATE_GENERATOR.events["reset_object_to_target"]
    pregrasps = dataclasses.replace(event, params={**event.params, "probability": 1.0})
    task = dataclasses.replace(
        RESET_STATE_GENERATOR, events={**RESET_STATE_GENERATOR.events, "reset_object_to_target": pregrasps}
    )
    generator = mdp2.mdp.StateGenerator(task, env.scene_data, env.device)
    accepted = generator.roll()
    assert accepted.any()

    robot = env.scene["robot"]
    robot.data.joint_pos.torch[:, robot.find_joints("panda_finger_joint.*")[0]] = 0.0
    mask = ProxyArray(wp.ones(NUM_ENVS, dtype=wp.bool, device=env.device))
    env.scene_data.commit(mask.warp, generator.mdp.reset_writes)
    mdp2.evaluate(generator.mdp, generator.state, generator.transition)
    assert generator.transition.terminated.torch[accepted].all()


def test_play_mode_starts_the_curricula_at_their_end_without_closing_speed_randomization():
    """The play scripts' config starts both curricula at full difficulty and plays at the datasheet gripper speed."""
    from isaaclab_tasks.utils.hydra import resolve_task_config

    cfg, _ = resolve_task_config("Isaac-Lift-Franka-MDP2", None, play_mode=True, overrides=[])
    for name in ("adr", "penalty_curriculum"):
        params = cfg.task.events[name].params
        assert params["init_difficulty"] == params["max_difficulty"] and params["promotion_only"]
    assert "gripper_closing_speed" not in cfg.task.events
