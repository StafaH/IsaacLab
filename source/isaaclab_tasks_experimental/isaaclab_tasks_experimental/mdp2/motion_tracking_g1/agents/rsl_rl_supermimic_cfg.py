# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL SuperMimic configuration of the MDP2 G1 motion tracking task: the MDP1 task's, on its MDP2 differentiable
task, logged apart."""

import dataclasses
from copy import deepcopy

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl.supermimic_cfg import RslRlSuperMimicTaskCfg

from isaaclab_tasks.core.motion_tracking.config.g1.agents.rsl_rl_supermimic_cfg import (
    G1MotionSuperMimicRunnerCfg as MDP1G1MotionSuperMimicRunnerCfg,
)


@configclass
class MotionTrackingTaskCfg(RslRlSuperMimicTaskCfg):
    class_name = "isaaclab_tasks_experimental.mdp2.motion_tracking_g1.supermimic:MotionTrackingTask"

    def configure_env(self, env_cfg, runner_cfg, *, inference: bool = False):
        observations = env_cfg.task.observations
        if "state" not in observations:
            raise ValueError("SuperMimic requires presets=state_obs.")
        # The labels count the events of the self-collision penalty, as MDP1's task configuration copies its params.
        reward = env_cfg.task.rewards["self_collisions"]
        labels = observations["labels"]
        labels["self_collisions"] = dataclasses.replace(
            labels["self_collisions"], inputs=dict(reward.inputs), params=deepcopy(reward.params)
        )
        wm = runner_cfg.algorithm.world_model_cfg
        wm.replay_buffer_capacity = 1000 * env_cfg.scene.num_envs
        runner_cfg.algorithm.updates_per_step = (
            env_cfg.scene.num_envs * runner_cfg.replay_ratio / (wm.num_updates * wm.batch_size * (wm.window_length + 1))
        )


@configclass
class G1MotionSuperMimicRunnerCfg(MDP1G1MotionSuperMimicRunnerCfg):
    experiment_name = "g1_motion_tracking_mdp2"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.task_cfg = MotionTrackingTaskCfg()
