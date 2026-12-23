# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure goal completion independently of control costs and shaping rewards."""

import torch


def link_linear_velocity(data, worlds: slice, links: list[int] | slice) -> torch.Tensor:
    """Project current COM velocities to the link origins using their world orientations.

    The outer MDP2 graph can replay without advancing the host timestamp for
    Newton's derived body_link_vel_w buffer. Read the live state on every call.
    """
    from isaaclab.utils.math import quat_apply

    com = data.body_com_vel_w.torch[worlds, links]
    orientation = data.body_link_pose_w.torch[worlds, links, 3:7]
    offset = quat_apply(orientation, data.body_com_pos_b.torch[worlds, links])
    return com[..., :3] - torch.linalg.cross(com[..., 3:], offset)


def completed_goal(goal_reward: torch.Tensor, flags: torch.Tensor, deadline_index: int, truncated: torch.Tensor):
    """Require an at-goal deadline with no concurrent termination or time limit."""
    return (goal_reward > 0) & flags[:, deadline_index] & (flags.count_nonzero(dim=1) == 1) & ~truncated


def course_with_finish_clock(course):
    """Apply the remaining budget on the actual advance into the final leg.

    A negative renewal marks selected full starts. The regular course term leaves
    these clocks alone. Renew them here on every advance, including when MDP2
    refreshes the quantity for observations in the same control step.
    """

    def compute(
        episode,
        clip_root_pose,
        env_origins,
        root_link_pose_w,
        stage,
        advanced,
        episode_length,
        *,
        radius,
        height_tolerance,
    ):
        result = course(
            episode,
            clip_root_pose,
            env_origins,
            root_link_pose_w,
            stage,
            advanced,
            episode_length,
            radius=radius,
            height_tolerance=height_tolerance,
        )
        segment = -episode[:, 12]
        legs = (episode[:, 2] - episode[:, 0]) / episode[:, 11].clamp_min(1)
        deadline = torch.where(stage + 1 == legs, legs * segment, episode_length + segment)
        episode[:, 7] = torch.where((advanced > 0) & (segment > 0), deadline, episode[:, 7])
        return result

    return compute


class FinishClock:
    """Validate the final deadline and count extra exposure in whole-start worlds."""

    def __init__(self, legs: torch.Tensor, segment: int, worlds: int):
        self.legs = legs
        self.segment = segment
        self.counts = torch.zeros(5, device=legs.device, dtype=torch.long)
        self.duration = torch.zeros(worlds, device=legs.device, dtype=torch.long)
        self.previous = torch.zeros(worlds, device=legs.device)

    def check(self, episode, task, stage):
        """Inspect the active leg before the next action, including consecutive advances."""
        legs = self.legs[task]
        final = stage + 1 == legs
        self.duration.masked_fill_(~final, 0)
        self.late = final & (self.duration >= self.segment)
        self.duration.add_(final)
        self.counts[0] += final.sum()
        self.counts[1] += (final & (episode[:, 7] != legs * self.segment)).sum()
        self.counts[2] += self.late.sum()
        self.counts[4] += (final & (stage > self.previous + 1)).sum()
        self.previous.copy_(stage)

    def observe(self, holding):
        """Count extra transitions that actually earned the existing balance reward."""
        self.counts[3] += (self.late & holding).sum()

    def read(self):
        final, errors, extra, held, double = self.counts.tolist()
        if errors:
            raise RuntimeError(f"Incorrect course deadline on {errors} of {final} final-leg steps")
        self.counts.zero_()
        return {"final_steps": final, "extra_steps": extra, "extra_held": held, "multiple_advances": double}


def stillness(velocity: torch.Tensor, radius: float) -> torch.Tensor:
    """Scale the hold reward by motion relative to one goal radius per second.

    Use the root and both ankles. Holding the pelvis fixed while marching in place
    should earn less than standing still. No extra reward is available outside the goal.
    """
    mean_square = velocity.square().sum(-1).mean(-1)
    return (1.0 + mean_square / radius**2).reciprocal().nan_to_num()


class FinishMotion:
    """Measure mean root and ankle speeds in the final second of each held finish."""

    def __init__(self, worlds: int, steps: int, device):
        self.window = torch.zeros(steps, worlds, 2, device=device)
        self.cursor = 0

    def observe(self, velocity: torch.Tensor):
        """Record speed magnitudes before stepping, with the root first, then the two ankles."""
        speed = velocity.norm(dim=-1)
        self.window[self.cursor, :, 0] = speed[:, 0]
        self.window[self.cursor, :, 1] = speed[:, 1:].mean(1)
        self.cursor = (self.cursor + 1) % len(self.window)

    def finish(self, held: torch.Tensor):
        """A held finish guarantees every slot was written in the same episode."""
        return self.window.mean(0).masked_fill(~held[:, None], 0.0)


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


def set_drop_targets(poses, goals, geometry, distance):
    """Move only the landing targets along the rotated box normals, retaining height and heading."""
    edge, forward = geometry[:, :2], geometry[:, 3:]
    if not torch.allclose(poses[goals, :2], edge + 0.9 * forward, atol=1.0e-5):
        raise ValueError("Expected the original one-box target 90 cm beyond each far edge")
    poses[goals, :2] = edge + distance * forward


class DropHistory:
    """Pre-terminal milestones on the far side of the single box in a matched drop test."""

    def __init__(self, edge: torch.Tensor, direction: torch.Tensor, floor: torch.Tensor):
        self.edge = edge
        self.direction = direction
        self.floor = floor
        self.passed = torch.zeros(len(edge), 2, dtype=torch.bool, device=edge.device)
        self.arrived = torch.zeros(len(edge), dtype=torch.bool, device=edge.device)

    def enter(self, on_top: torch.Tensor) -> torch.Tensor:
        """Identify the first command after a real climb, excluding standing starts and later episodes."""
        entering = on_top & ~self.arrived
        self.arrived.logical_or_(on_top)
        return entering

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
