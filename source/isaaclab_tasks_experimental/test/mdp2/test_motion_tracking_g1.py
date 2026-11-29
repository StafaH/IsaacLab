# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the MDP2 port of the G1 motion tracking task ``Isaac-Motion-Tracking-G1``."""

import pytest
import torch

from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.datasets import MotionLoader

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

NUM_ENVS = 8


@pytest.fixture(scope="module")
def motion_file() -> str:
    """The clip of the task, downloaded once; the tests skip without it."""
    from isaaclab_tasks.core.motion_tracking.config.g1.env_cfg import G1CommandsCfg

    motion_file = G1CommandsCfg().motion.motion_file
    try:
        retrieve_file_path(motion_file)
    except Exception as error:
        pytest.skip(f"Cannot download the clip {motion_file}: {error}")
    return motion_file


@pytest.fixture(scope="module")
def mdp1(motion_file: str) -> tuple[dict[str, tuple], list[str], list[str], object]:
    """The observation shapes with the state_obs preset, reward terms, termination terms, and differentiable task of
    the MDP1 task, with few worlds."""
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_tasks.core.motion_tracking.config.g1.env_cfg import G1MotionTrackingEnvCfg
    from isaaclab_tasks.core.motion_tracking.supermimic import MotionTrackingTask
    from isaaclab_tasks.utils.hydra import resolve_presets

    cfg = resolve_presets(G1MotionTrackingEnvCfg(), ("state_obs",))
    cfg.scene.num_envs = 2
    cfg.sim.device = "cuda:0"
    env = ManagerBasedRLEnv(cfg)
    try:
        observations, _ = env.reset()
        shapes = {group: tuple(values.shape[1:]) for group, values in observations.items()}
        task = MotionTrackingTask(env, device=env.device)
        return shapes, env.reward_manager.active_terms, env.termination_manager.active_terms, task
    finally:
        env.close()


def test_resets_onto_the_reference_and_steps_as_one_graph_like_mdp1(motion_file: str, mdp1):
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnv
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.env_cfg import (
        G1MotionTrackingEnvCfg,
        G1MotionTrackingPhysicsCfg,
    )

    from isaaclab_tasks.utils.hydra import resolve_presets

    shapes, rewards, terminations, _ = mdp1

    cfg = resolve_presets(G1MotionTrackingEnvCfg())
    cfg.sim.physics = G1MotionTrackingPhysicsCfg().newton_mjwarp
    cfg.sim.device = "cuda:0"
    cfg.scene.num_envs = NUM_ENVS
    cfg.seed = 0
    # Without the perturbations, a reset puts the robot exactly on its start frame.
    reset = cfg.task.events["reset_to_motion"]
    reset.params.update(pose_range={}, velocity_range={}, joint_position_range=(0.0, 0.0))
    env = MDP2RLEnv(cfg)
    try:
        observations, _ = env.reset()
        assert {group: tuple(values.shape[1:]) for group, values in observations.items()} == {
            group: shapes[group] for group in ("policy", "critic")
        }
        assert list(cfg.task.rewards) == rewards and list(cfg.task.terminations) == terminations

        # Root, joints, and forward kinematics of the anchor match the clip, in the robot's joint and body order.
        robot = env.scene["robot"]
        motion = MotionLoader(motion_file, robot.body_names, robot.joint_names, env.device)
        start = env.state.arrays[mdp2.term_state("events.reset_to_motion", "start")].torch.long()
        assert len(start.unique()) > 1
        origins = env.scene.env_origins
        limits = robot.data.soft_joint_pos_limits.torch
        joint_pos = motion.joint_pos[start].clamp(limits[..., 0], limits[..., 1])
        torch.testing.assert_close(robot.data.joint_pos.torch, joint_pos)
        torch.testing.assert_close(robot.data.joint_vel.torch, motion.joint_vel[start])
        torso = robot.body_names.index("torso_link")
        # The bodies past a clamped joint leave the clip, so the torso is compared in the worlds without one.
        unclamped = (joint_pos == motion.joint_pos[start]).all(-1)
        assert unclamped.any()
        for body, worlds, atol in ((0, slice(None), 1.0e-5), (torso, unclamped, 1.0e-4)):
            pose = robot.data.body_link_pose_w.torch[worlds, body]
            expected = motion.body_pos_w[start, body][worlds] + origins[worlds]
            torch.testing.assert_close(pose[:, :3], expected, atol=atol, rtol=0.0)
            # Quaternions, (x, y, z, w), match up to their sign.
            alignment = (pose[:, 3:] * motion.body_quat_w[start, body][worlds]).sum(-1).abs()
            torch.testing.assert_close(alignment, torch.ones_like(alignment), atol=atol, rtol=0.0)

        # The training scripts start episodes at random lengths, which the reference frame does not follow.
        env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=400)
        ended = torch.zeros(NUM_ENVS, dtype=torch.bool, device=env.device)
        for _ in range(3):
            _, reward, terminated, truncated, _ = env.step(torch.zeros(NUM_ENVS, env.mdp.action_dim, device=env.device))
            ended |= terminated | truncated
        assert env.num_graphs == 1
        assert reward.shape == (NUM_ENVS,) and torch.isfinite(reward).all()
        # Observations show the frame after the one the step tracked.
        observed = env.state.arrays[mdp2.quantities.next_motion_frame].torch.long()
        assert not ended.all() and torch.equal(observed[~ended], (start + 4)[~ended])
    finally:
        env.close()


def test_supermimic_heads_match_the_environment_and_mdp1(motion_file: str, mdp1):
    """The state_obs groups have MDP1's layout, and the differentiable task gives the environment's rewards and
    terminations, and MDP1's task's values, on the environment's transitions."""
    from isaaclab_experimental.envs import MDP2RLEnv
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.agents.rsl_rl_supermimic_cfg import (
        G1MotionSuperMimicRunnerCfg,
    )
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.env_cfg import G1MotionTrackingEnvCfg
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.supermimic import MotionTrackingTask

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg

    from isaaclab_tasks.utils.hydra import resolve_presets

    shapes, _, _, reference = mdp1
    cfg = resolve_presets(G1MotionTrackingEnvCfg(), ("state_obs",))
    cfg.scene.num_envs = 32
    cfg.sim.device = "cuda:0"
    cfg.seed = 0
    configure_rsl_rl_env_cfg(cfg, G1MotionSuperMimicRunnerCfg())

    env = MDP2RLEnv(cfg)
    try:
        observations, _ = env.reset()
        # The agent moves the reference joint command from the policy group to the actor goal.
        expected = {**shapes, "policy": (shapes["policy"][0] - shapes["actor_goal"][0],)}
        assert {group: tuple(values.shape[1:]) for group, values in observations.items()} == expected
        task = MotionTrackingTask(env, device=env.device)
        assert list(task.rewards) == list(reference.rewards) and task.num_labels == reference.num_labels

        generator = torch.Generator(env.device).manual_seed(0)
        previous = torch.zeros(env.num_envs, task.action_history_length, task.num_actions, device=env.device)
        terminations = 0
        for _ in range(30):
            actions = 0.2 * torch.randn(env.num_envs, task.num_actions, device=env.device, generator=generator)
            successors, rewards, terminated, truncated, extras = env.step(actions)
            done = terminated | truncated
            # The successors of the worlds that ended are their observations before the reset.
            final = {
                key: torch.where(done[:, None], extras["final_obs"][key], successors[key])
                for key in ("state", "labels")
            }
            state = task.representation.unflatten(observations["state"])
            successor = task.representation.unflatten(final["state"])
            goal = observations["goal"]
            args = (state, actions, successor, goal, previous, final["labels"])
            torch.testing.assert_close(task.reward(*args), rewards, atol=1e-5, rtol=0.0)
            margins = torch.stack(task._termination_margins(successor, goal), -1)
            assert torch.equal(margins.amax(-1) > 0, terminated)
            terminations += int(terminated.sum())
            # MDP1's task gives the same values for the same transitions.
            for name, value in reference.reward_terms(*args).items():
                torch.testing.assert_close(task.reward_terms(*args)[name], value, atol=1e-6, rtol=0.0)
            torch.testing.assert_close(
                task.termination_prob(successor, goal), reference.termination_prob(successor, goal), atol=1e-6, rtol=0
            )
            previous = torch.cat((previous[:, 1:], actions[:, None]), 1)
            previous[done] = 0.0
            observations = {key: value.clone() for key, value in successors.items()}
        assert terminations > 0
    finally:
        env.close()


def test_supermimic_trains_with_cuda_graphs(motion_file: str):
    from isaaclab_experimental.envs import MDP2RLEnv
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.agents.rsl_rl_supermimic_cfg import (
        G1MotionSuperMimicRunnerCfg,
    )
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.env_cfg import G1MotionTrackingEnvCfg

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
        configure_rsl_rl_env_cfg,
        create_rsl_rl_runner,
        wrap_rsl_rl_env,
    )

    from isaaclab_tasks.utils.hydra import resolve_presets

    cfg = resolve_presets(G1MotionTrackingEnvCfg(), ("state_obs",))
    cfg.scene.num_envs = 16
    cfg.sim.device = "cuda:0"
    agent_cfg = G1MotionSuperMimicRunnerCfg()
    agent_cfg.device = "cuda:0"
    # Enough replay per step for learner updates within the steps.
    agent_cfg.replay_ratio = 20_000
    world_model = agent_cfg.algorithm.world_model_cfg
    world_model.batch_size, world_model.num_updates = 64, 1
    agent_cfg.algorithm.policy_batch_size, agent_cfg.algorithm.horizon = 64, 4
    configure_rsl_rl_env_cfg(cfg, agent_cfg)
    env = wrap_rsl_rl_env(MDP2RLEnv(cfg), agent_cfg)
    try:
        runner = create_rsl_rl_runner(env, agent_cfg)
        assert runner.alg.use_cuda_graph
        runner.learn(num_learning_iterations=30)
        assert runner.alg.num_learner_updates > 0
    finally:
        env.close()


def test_failures_late_in_a_long_reference_count_in_their_bin():
    """MDP1 credits a failure at frame ``f`` of ``F`` frames to bin ``f * B // F``; ``f * B`` exceeds 32 bits for the
    441,140 frames and 8,823 bins of LAFAN1's 40 clips."""
    import warp as wp
    from isaaclab_tasks_experimental.mdp2.motion_tracking_g1.mdp import _credit_failures

    frames, bins, frame = 441_140, 8_823, 400_000
    step_failures = wp.zeros(bins, dtype=float, device="cuda:0")
    one = wp.array([True], dtype=wp.bool, device="cuda:0")
    wp.launch(
        _credit_failures,
        dim=1,
        inputs=[
            one,
            one,
            wp.array([10.0], dtype=float, device="cuda:0"),
            wp.array([float(frame - 10)], dtype=float, device="cuda:0"),
            wp.full(frames, float(frames), dtype=float, device="cuda:0"),
            frames,
            step_failures,
        ],
        device="cuda:0",
    )
    assert step_failures.numpy().nonzero()[0].tolist() == [frame * bins // frames]
