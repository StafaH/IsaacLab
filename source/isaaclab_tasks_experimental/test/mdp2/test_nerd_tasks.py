# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 tasks on their neural robot dynamics presets, with the models that ``scripts/neural`` trains for them."""

from pathlib import Path

import gymnasium as gym
import isaaclab_tasks_experimental  # noqa: F401
import pytest
import torch

from isaaclab.paths import ISAACLAB_ROOT

from isaaclab_tasks.utils import resolve_task_config

pytestmark = [pytest.mark.kitless, pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")]

NERD_TASKS = {
    # Task: (physics preset, policy observation and action dimensions of the MDP1 task under the same preset)
    "IsaacContrib-Velocity-Flat-AnymalC-MDP2": ("newton_nerd", 48, 12),
    "Isaac-Reorient-Cube-Allegro-MDP2": ("newton_mjwarp_nerd", 124, 16),
    "Isaac-Reach-Franka-MDP2": ("newton_nerd", 32, 7),
}


@pytest.mark.parametrize("task_name", sorted(NERD_TASKS))
def test_mdp2_task_steps_on_its_neural_model(task_name):
    """The task builds on its neural preset with the spaces of the MDP1 task, and captures the model's step in the
    one graph of a step."""
    preset, observation_dim, action_dim = NERD_TASKS[task_name]
    env_cfg, _ = resolve_task_config(task_name, None, overrides=[f"physics={preset}"])
    # The preset names its model relative to the repository, where scripts/neural/train.py saves it.
    checkpoint = Path(ISAACLAB_ROOT) / env_cfg.sim.physics.solver_cfg.checkpoint
    if not checkpoint.is_file():
        pytest.skip(f"No trained model at {checkpoint}; record and train it with scripts/neural.")
    env_cfg.sim.physics.solver_cfg.checkpoint = str(checkpoint)
    env_cfg.sim.device = "cuda:0"
    env_cfg.scene.num_envs = 4
    env = gym.make(task_name, cfg=env_cfg)
    try:
        obs, _ = env.reset(seed=0)
        assert obs["policy"].shape[1:] == (observation_dim,)
        assert env.action_space.shape[1:] == (action_dim,)
        for _ in range(3):
            actions = 2.0 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1.0
            obs, reward, _, _, _ = env.step(actions)
        assert all(torch.isfinite(value).all() for value in [*obs.values(), reward])
        assert env.unwrapped.num_graphs == 1
    finally:
        env.close()
