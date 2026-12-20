# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go1 velocity tracking on flat ground, with its learned actuator network."""

from isaaclab_experimental import mdp2

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.unitree import UNITREE_GO1_CFG

from ...velocity_env_cfg import (
    FlatVelocityEnvCfg,
    FlatVelocityPhysicsCfg,
    FlatVelocitySceneCfg,
    joints,
    robot,
)
from ..unitree import UnitreeFlatTaskCfg

_FLAT_DEFAULTS = FlatVelocityEnvCfg()
_FLAT_MJWARP = FlatVelocityPhysicsCfg().newton_mjwarp
_GO1_MJWARP = replace(_FLAT_MJWARP, solver_cfg=replace(_FLAT_MJWARP.solver_cfg, njmax=60, nconmax=25))


@configclass
class ActionsCfg:
    joint_pos = mdp2.DirectAction(robot.joint_pos_target, scale=0.25, offset=robot.default_joint_pos, subset=joints)


@configclass
class UnitreeGo1FlatTaskCfg(UnitreeFlatTaskCfg):
    actions: ActionsCfg = ActionsCfg()


@configclass
class UnitreeGo1FlatEnvCfg(FlatVelocityEnvCfg):
    sim: SimulationCfg = replace(
        _FLAT_DEFAULTS.sim, physics=FlatVelocityPhysicsCfg(newton_mjwarp=_GO1_MJWARP, default=_GO1_MJWARP)
    )
    scene: FlatVelocitySceneCfg = FlatVelocitySceneCfg(
        num_envs=4096, env_spacing=2.5, robot=replace(UNITREE_GO1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    )
    task: UnitreeGo1FlatTaskCfg = UnitreeGo1FlatTaskCfg()
