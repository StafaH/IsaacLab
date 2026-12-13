# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terms of the parkour task."""

from .events import start_episode
from .observations import episode_b, goal_b, remaining_time, root_height_above
from .quantities import at_goal, course, goal
from .rewards import contact_excess, contact_exp, failed, goal_reached, hand_contact, joint_power_l1, waypoint_reached
from .terminations import (
    above_limit,
    after_steps,
    contact_above_column,
    end_effector_height_lost,
    joint_speed_above,
    left_tile,
)
from .terrains import ClipBoxesTerrainCfg, CompactTerrainGenerator
