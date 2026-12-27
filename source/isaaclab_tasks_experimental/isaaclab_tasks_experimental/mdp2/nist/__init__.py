# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST assembly, written with MDP2."""

import gymnasium as gym

from isaaclab_tasks.contrib.nist.config import agents

gym.register(
    id="IsaacContrib-NIST-Franka-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.nist_env_cfg:NISTMDP2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:NISTPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
