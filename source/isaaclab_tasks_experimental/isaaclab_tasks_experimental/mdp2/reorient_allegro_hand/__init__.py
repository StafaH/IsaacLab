# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP2 in-hand cube reorientation with the Allegro hand."""

import gymnasium as gym

gym.register(
    id="Isaac-Reorient-Cube-Allegro-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reorient_env_cfg:AllegroHandReorientEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.core.reorient.config.allegro_hand.agents.rsl_rl_ppo_cfg:AllegroHandManagerPPORunnerCfg"
        ),
        "default_agent": "rsl_rl",
    },
)
