# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL configuration for Kuka Allegro stacking."""

from isaaclab.utils import configclass, replace

from ..franka.agents.rsl_rl_ppo_cfg import FrankaStackPPORunnerCfg


@configclass
class KukaAllegroStackPPORunnerCfg(FrankaStackPPORunnerCfg):
    """Train the 23-joint Kuka Allegro state policy with PPO."""

    experiment_name = "stack_kuka_allegro"
    algorithm = replace(FrankaStackPPORunnerCfg().algorithm, entropy_coef=1.0e-4)
