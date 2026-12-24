# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Select practice tasks using independent on-policy rollouts that start at the beginning of a course."""

import torch
from torch.nn import functional as F


def vary_landings(poses: torch.Tensor, first: torch.Tensor, stride: torch.Tensor, legs: torch.Tensor, radius: float):
    """Spread the five landing commands on each training line between one goal radius and 90 cm.

    Rows index non-flat levels and columns index layouts. Rotate the five distances
    with level and layout so the short stops occur at different crossings. The
    generator repeats each waypoint five times. Shift all copies together so a
    practice reset at a landing and a command on arrival agree about its position.
    """
    if not 0 < radius < 0.9 or first.ndim != 2 or not first.numel() or not ((stride == 5) & (legs == 10)).all():
        raise ValueError("Expected five-box training lines with five frames per waypoint and radius below 90 cm")
    levels, layouts = first.shape
    level = torch.arange(levels, device=poses.device)[:, None, None]
    layout = torch.arange(layouts, device=poses.device)[None, :, None]
    crossing = torch.arange(5, device=poses.device)
    landing = first[..., None] + stride[..., None] * (2 * crossing + 2)
    top = landing - stride[..., None]
    forward = poses[landing, :2] - poses[top, :2]
    if (forward.norm(dim=-1) <= 0.9).any():
        raise ValueError("Each top waypoint must be behind the far edge")
    rank = (level + layout + crossing) % 5
    distance = torch.linspace(radius, 0.9, 5, device=poses.device)[rank]
    shift = (distance - 0.9)[..., None] * F.normalize(forward, dim=-1)
    copies = landing[..., None] + torch.arange(-2, 3, device=poses.device)
    poses[copies, :2] += shift[..., None, :]


def vary_walk_distance(
    offset: torch.Tensor, eligible: torch.Tensor, segment: torch.Tensor, fraction: torch.Tensor, radius: float
) -> torch.Tensor:
    """Start flat practice at a uniform remaining distance outside the waypoint radius.

    Keep the waypoint direction and all later targets. No shortened walk should grant
    a waypoint at reset or change a displaced start, a full attempt, or a motion task.
    """
    length = segment.norm(dim=-1)
    scale = fraction * (length - radius).clamp_min(0.0) / length.clamp_min(radius)
    result = offset.clone()
    result[:, :2] = torch.where(eligible[:, None], segment * scale[:, None], offset[:, :2])
    return result


def tournament(scores: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """Distribution of the better of two uniform draws with replacement, breaking ties uniformly.

    Run a separate tournament per objective. No temperature, and even a unique last-place
    task wins when drawn twice. Missing data should tie at the neutral score.
    """
    difference = scores[:, :, None] - scores[:, None, :]
    wins = ((difference.sign() + 1) * eligible[:, None, :]).sum(-1)
    return (eligible * wins) / eligible.sum(1, keepdim=True).square()


def preserve_walk_share(weights: torch.Tensor, eligible: torch.Tensor, walking: torch.Tensor) -> torch.Tensor:
    """Apply failure priorities within walks and within other clips at uniform group mass.

    Every eligible clip has a positive weight from the exploration floor. Both groups
    must have members. Their reset shares are proportional to their eligible clip counts.
    """
    groups = torch.stack((eligible & walking, eligible & ~walking))
    priority = groups * weights
    mass = groups.sum(dim=1, keepdim=True) / eligible.sum()
    return (mass * priority / priority.sum(dim=1, keepdim=True)).sum(dim=0)


def shuffle_allocation(weights: torch.Tensor, eligible: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Break score-to-task correspondence while preserving each role's distribution of probabilities.

    Sorting puts eligible columns first in both permutations. Randomize their destinations
    independently within each role, using a stream separate from policy exploration.
    """
    source = eligible.long().argsort(dim=1, descending=True, stable=True)
    noise = torch.rand(weights.shape, generator=generator, device=weights.device)
    destination = noise.masked_fill(~eligible, 2.0).argsort(dim=1)
    return torch.empty_like(weights).scatter_(1, destination, weights.gather(1, source))


def alignment(features: torch.Tensor, ascent: torch.Tensor, family: torch.Tensor) -> torch.Tensor:
    """Cosine of each practice gradient with the balanced course direction for the last affine layer.

    Rows are [course worlds, practice worlds]. The head gradient of sample i is the outer
    product of its action-space ascent and hidden features (including the bias). Contract
    directly with the two target matrices to avoid materializing a Jacobian per sample.
    """
    n = family.shape[0]
    reference = torch.stack([(ascent[:n] * weight[:, None]).T @ features[:n] for weight in family.T])
    direction = F.normalize(reference.flatten(1), dim=1).sum(0)
    direction = F.normalize(direction, dim=0).view_as(reference[0])
    return ((F.normalize(ascent[n:], dim=1) @ direction) * F.normalize(features[n:], dim=1)).sum(1)


class CourseTransfer:
    """Estimate first-order agreement with goal-world PPO before each optimizer update.

    Course worlds always occupy the first columns of the rollout. They contribute to PPO
    but never vote for themselves in the practice sampler. No evaluation data is used.
    """

    def __init__(self, learner, targets: torch.Tensor, tower: torch.Tensor, num_tasks: int):
        self.num_targets = targets.numel()
        self.family = F.one_hot(tower[targets].long(), 2).float().repeat(learner.steps, 1)
        self.sources = torch.empty(
            (learner.steps, learner.num_envs - self.num_targets), device=targets.device, dtype=torch.long
        )
        self.total = torch.zeros(2, num_tasks, device=targets.device)
        self.count = torch.zeros_like(self.total)
        learner.capture_head_inputs()

    @torch.no_grad()
    def observe(self, learner):
        """Score the rollout at the behavior means and their own action-time features."""
        flat = learner.flat
        # At the behavior policy the unclipped PPO ratio is one. Include the imitation
        # gradient only where the tracker actually supplied a label.
        means = flat["means"]
        ascent = (flat["actions"] - means) * flat["advantages"][:, None] / learner.old_std.square()
        ascent *= learner.rl_coef
        if "targets" in flat:
            ascent += 2 * learner.imitation_coef * flat["target_weights"][:, None] * (flat["targets"] - means)
        features = F.pad(learner.head_inputs.flatten(0, 1), (0, 1), value=1.0)

        def by_role(values):
            rows = values.view(learner.steps, learner.num_envs, -1)
            return torch.cat([rows[:, : self.num_targets].flatten(0, 1), rows[:, self.num_targets :].flatten(0, 1)])

        score = alignment(by_role(features), by_role(ascent), self.family)
        index = self.sources.flatten()
        self.total.view(-1).index_add_(0, index, score)
        self.count.view(-1).index_add_(0, index, torch.ones_like(score))

    def read(self) -> torch.Tensor:
        """Return mean cosine per objective and task since the previous read."""
        result = self.total / self.count.clamp_min(1)
        self.total.zero_()
        self.count.zero_()
        return result


class CourseLadder:
    """Give each course family a terrain frontier using only trajectories from its training starts.

    Rows in stages index ascending height fractions. Each column is the same route across levels.
    Full worlds try the current frontier. Practice can preview one harder level. Advance after
    covering half the waypoints on average, counting only complete episodes at the current level.
    """

    def __init__(self, stages, tower, eligible):
        device = stages.device
        self.stages = stages
        self.family = tower[stages[-1]].long()
        self.level = torch.zeros(2, device=device, dtype=torch.long)
        self.count = torch.zeros(2, 2, device=device)
        self.eligible = eligible.clone()
        self.rank = torch.zeros_like(tower, dtype=torch.long)
        self.group = torch.zeros_like(self.rank)
        self.rank[stages] = torch.arange(len(stages), device=device)[:, None]
        self.group[stages] = self.family[None, :]
        self.columns = torch.arange(stages.shape[1], device=device)

    def routes(self):
        """Training tasks for the next resets, preserving the family assigned to each world."""
        return self.stages[self.level[self.family], self.columns]

    def height_fraction(self):
        """Mean fraction of the two height curricula completed, independent of route counts."""
        return self.level.float().mean() / max(1, len(self.stages) - 1)

    def record(self, tasks, ended, progress):
        """Exclude episodes still in flight from earlier, easier levels."""
        valid = ended * (self.rank[tasks] == self.level[self.family])
        self.count.index_add_(1, self.family, torch.stack([valid, progress * valid]))

    def advance(self):
        episodes, covered = self.count
        self.level.add_((episodes > 0) & (2 * covered >= episodes)).clamp_max_(len(self.stages) - 1)
        self.count.zero_()

    def mask(self):
        return self.eligible & (self.rank <= self.level[self.group] + 1)
