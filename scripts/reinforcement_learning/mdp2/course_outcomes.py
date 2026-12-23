# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure goal completion independently of control costs and shaping rewards."""

import torch


def completed_goal(goal_reward: torch.Tensor, flags: torch.Tensor, deadline_index: int, truncated: torch.Tensor):
    """Require an at-goal deadline with no concurrent termination or time limit."""
    return (goal_reward > 0) & flags[:, deadline_index] & (flags.count_nonzero(dim=1) == 1) & ~truncated


class FinishHistory:
    """Track consecutive control intervals inside the last goal until the terminal transition."""

    def __init__(self, goal: torch.Tensor, steps: int, height_tolerance: float, min_upright: float):
        self.goal = goal
        self.steps = steps
        self.height_tolerance = height_tolerance
        self.min_upright = min_upright
        self.duration = torch.zeros(len(goal), dtype=torch.long, device=goal.device)

    def observe(self, pose: torch.Tensor, final_leg: torch.Tensor, radius: torch.Tensor):
        """Check the state before stepping, since the simulator resets terminal worlds immediately."""
        delta = pose[:, :3] - self.goal
        upright = 1.0 - 2.0 * pose[:, 3:5].square().sum(dim=1)
        near = (delta[:, :2].square().sum(dim=1) < radius.square()) & (delta[:, 2].abs() < self.height_tolerance)
        self.duration.add_(1).masked_fill_(~(final_leg & near & (upright > self.min_upright)), 0)

    def finish(self, success: torch.Tensor, done: torch.Tensor):
        """The terminal state itself must also meet the MDP's goal and safety conditions."""
        stable = success & (self.duration >= self.steps)
        self.duration.masked_fill_(done, 0)
        return stable
