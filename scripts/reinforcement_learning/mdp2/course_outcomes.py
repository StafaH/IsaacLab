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
        self.settled = torch.zeros(len(goal), dtype=torch.bool, device=goal.device)

    def observe(self, pose: torch.Tensor, final_leg: torch.Tensor, radius: torch.Tensor):
        """Check the state before stepping, since the simulator resets terminal worlds immediately."""
        delta = pose[:, :3] - self.goal
        upright = 1.0 - 2.0 * pose[:, 3:5].square().sum(dim=1)
        near = (delta[:, :2].square().sum(dim=1) < radius.square()) & (delta[:, 2].abs() < self.height_tolerance)
        self.duration.add_(1).masked_fill_(~(final_leg & near & (upright > self.min_upright)), 0)
        self.settled.logical_or_(self.duration >= self.steps)

    def finish(self, success: torch.Tensor, done: torch.Tensor):
        """The terminal state itself must also meet the MDP's goal and safety conditions."""
        stable = success & (self.duration >= self.steps)
        self.duration.masked_fill_(done, 0)
        self.settled.masked_fill_(done, False)
        return stable


class DropHistory:
    """Pre-terminal milestones on the far side of the single box in a matched drop test."""

    def __init__(self, edge: torch.Tensor, direction: torch.Tensor, floor: torch.Tensor):
        self.edge = edge
        self.direction = direction
        self.floor = floor
        self.passed = torch.zeros(len(edge), 2, dtype=torch.bool, device=edge.device)

    def observe(self, feet: torch.Tensor, vertical_force: torch.Tensor, descending: torch.Tensor):
        """Track whether either ankle cleared the edge and a foot carried load near the lower floor.

        A foot must meet all three conditions at once. A sole on the top surface can still carry
        load while the other leg swings over the edge. The final, possibly unsafe, impact on the
        reset step is deliberately excluded.
        """
        beyond = ((feet[:, :, :2] - self.edge[:, None]) * self.direction[:, None]).sum(-1) > 0
        low = (feet[:, :, 2] - self.floor[:, None]).abs() < 0.12
        supported = low & (vertical_force > 30.0)
        self.passed[:, 0] |= descending & beyond.any(dim=1)
        self.passed[:, 1] |= descending & (beyond & supported).any(dim=1)
