# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka pick-and-place with cameras, for evaluating vision-language-action policies, written with MDP2."""

import gymnasium as gym

gym.register(
    id="Isaac-PickPlace-Franka-MDP2",
    entry_point="isaaclab_experimental.envs:MDP2RLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.pick_place_env_cfg:PickPlaceEnvCfg"},
)
