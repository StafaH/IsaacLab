# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat velocity tracking shared by Unitree A1 and Go1."""

from isaaclab.utils import configclass, replace

from .. import velocity_env_cfg as shared
from ..velocity_env_cfg import VELOCITY_TASK, contact_forces, robot

base = robot.bodies("trunk")
_BASE_CONTACT = VELOCITY_TASK.terminations.base_contact
_BASE_MASS = VELOCITY_TASK.events.add_base_mass
_BASE_COM = VELOCITY_TASK.events.base_com


@configclass
class RewardsCfg(shared.RewardsCfg):
    action_rate_l2 = replace(VELOCITY_TASK.rewards.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg(shared.TerminationsCfg):
    base_contact = replace(_BASE_CONTACT, inputs={**_BASE_CONTACT.inputs, "body_ids": contact_forces.bodies("trunk")})


@configclass
class EventsCfg(shared.EventsCfg):
    add_base_mass = replace(_BASE_MASS, inputs={**_BASE_MASS.inputs, "body_ids": base})
    base_com = replace(_BASE_COM, inputs={**_BASE_COM.inputs, "body_ids": base})


@configclass
class UnitreeFlatTaskCfg(shared.VelocityTaskCfg):
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
