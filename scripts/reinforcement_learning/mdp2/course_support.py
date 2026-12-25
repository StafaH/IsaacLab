# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Reward and audit hand support before foot placement on tall generated G1 ledges."""

import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from isaaclab_experimental import mdp2

from isaaclab.utils.math import quat_apply

MIN_RISE = 0.45
PAD_RADIUS = 0.04
LOAD = 50.0  # N, the same threshold as hand tracking
SAMPLES = 3
CONTACT_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
PAD_MOUNTS = ((0.0415, 0.003, 0.0), (0.0415, -0.003, 0.0))
APPROACH_FRAMES = 18  # Equal budgets for the last 0.6 s of approach and the entire recorded push.


@wp.func
def _missed_support(world: int, missed: wp.array(dtype=float)) -> bool:
    return missed[world] > 0.5


def support_termination():
    """Consume the post-step contact decision on the next MDP2 transition."""
    return mdp2.Termination(mdp2.Term(warp=_missed_support, state={"missed": mdp2.State(persistent=True)}), inputs={})


def ledges(layout, poses):
    """Per destination, return leading edge center, approach direction and actual change of surface height.

    Generated climbs approach perpendicular to the destination face. A turn on the same
    platform or a change in the reference pelvis height must never trigger a climb.
    """
    result = np.zeros((len(poses), 6), dtype=np.float32)
    for box in layout["boxes"]:
        center, size = np.asarray(box["centre"]), np.asarray(box["size"])
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        rotation = np.array([[c, -s], [s, c]])
        local = (poses[:, :2] - center[:2]) @ rotation
        top = center[2] + size[2] / 2
        inside = (np.abs(local) <= size[:2] / 2).all(1) & (top > result[:, 2])
        x, y, z, w = poses[inside, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
        axes = forward @ rotation
        main = np.abs(axes).argmax(1)
        direction = rotation.T[main] * np.sign(np.take_along_axis(axes, main[:, None], axis=1))
        result[inside, :2] = center[:2] - direction * (size[main, None] / 2)
        result[inside, 2] = top
        result[inside, 3:5] = direction
    result[1:, 5] = np.diff(result[:, 2])
    return result


def course_ledges(folder, names, tasks, stride, poses):
    """Index course geometry by the same destination frame as the active MDP2 waypoint."""
    table = np.zeros((len(poses), 6), dtype=np.float32)
    local = poses.cpu().numpy()
    for name, (_, start, last, _), gap in zip(names, tasks.tolist(), stride.tolist(), strict=True):
        if gap:
            clip, level, _ = name.split()
            layout = json.loads((Path(folder) / f"{clip}_{level}.json").read_text())
            indices = slice(start, last + 1, gap)
            table[indices] = ledges(layout, local[indices])
    return torch.as_tensor(table, device=poses.device)


def pad_centers(wrists, mounts):
    """World centers of the two rubber spheres on the 29 DoF G1 asset."""
    return wrists[..., :3] + quat_apply(wrists[..., 3:7], mounts.expand_as(wrists[..., :3]))


def placements(points, edge, force):
    """Score a bilateral reach and detect load on this top face, excluding the side wall and the floor.

    The first two points are wrist pads, followed by the ankles. Positions use the
    same origin as the edge. Forces are signed world vertical components in newtons.
    """
    delta = points - edge[:, None, :3]
    dx, dy = edge[:, 3:5].unbind(1)
    x = delta[..., 0] * dx[:, None] + delta[..., 1] * dy[:, None]
    y = delta[..., 1] * dx[:, None] - delta[..., 0] * dy[:, None]
    z = delta[..., 2]
    # Typical inset and separation in the five single-step training demonstrations.
    lateral = torch.stack((y[:, 0] - 0.19, y[:, 1] + 0.19), dim=1)
    distance2 = (x[:, :2] - 0.11).square() + lateral.square() + (z[:, :2] - PAD_RADIUS).square()
    reach = torch.exp(-distance2 / 0.30**2)
    on_top = (x[:, :2] >= 0) & (x[:, :2] < 0.55) & (y[:, :2].abs() < 0.60)
    pad = on_top & ((z[:, :2] - PAD_RADIUS).abs() < 0.03) & (force[:, :2] >= LOAD)
    foot = (x[:, 2:] > -0.14) & (z[:, 2:].abs() < 0.16) & (force[:, 2:] >= LOAD)
    return reach, pad, foot.any(1)


def approach_state(edge, centers, pelvis, velocity):
    """Express both pads, the pelvis and a short displacement in the frame of the leading edge."""
    positions = torch.cat((centers, pelvis[:, None]), dim=1) - edge[:, None, :3]
    # Express speed in meters over the same 1/3 s horizon as the survival delay.
    vectors = torch.cat((positions, velocity[:, None] / 3), dim=1)
    c, s = edge[:, 3:5].unbind(1)
    x, y, z = vectors.unbind(2)
    return torch.cat((c[:, None] * x + s[:, None] * y, c[:, None] * y - s[:, None] * x, z), dim=1)


class ApproachMatch:
    """Online monotone alignment of a climb to a single recorded approach and push.

    Each new pose can advance a path by one frame, wait, or start a new path anywhere.
    The maximum over paths pays only improvements. One swipe cannot cover an entire
    approach and waiting at a ledge cannot generate unbounded returns. Recorded pads
    provide geometry only. The push portion needs actual upward load in simulation.
    """

    def __init__(self, paths, count):
        clips, steps, features = paths.shape
        if steps != 2 * APPROACH_FRAMES or features != 12 or not clips:
            raise ValueError("Expected a pair of complete reach and push windows per clip")
        reference = paths.flatten(0, 1)
        self.reference = reference.T.contiguous()
        self.bias = reference.square().sum(1)
        self.scores = paths.new_zeros(count, clips, steps)
        self.best = paths.new_zeros(count)

    def step(self, state, fresh, reaching, pushing):
        """Return the new fraction covered, with half of the push credit available per loaded pad."""
        self.scores.masked_fill_(fresh[:, None, None], 0)
        self.best.masked_fill_(fresh, 0)
        distance = torch.addmm(self.bias, state, self.reference, alpha=-2) + state.square().sum(1, keepdim=True)
        match = torch.exp(-distance.clamp_min(0) / 0.30**2).nan_to_num().view_as(self.scores)
        match[:, :, :APPROACH_FRAMES] *= reaching[:, None, None]
        match[:, :, APPROACH_FRAMES:] *= pushing.float().mean(1)[:, None, None]
        # Read the preceding frame from the previous timestep, never the new score.
        match[:, :, 1:] += self.scores[:, :, :-1]
        self.scores.copy_(torch.maximum(self.scores, match))
        best = self.scores.amax((1, 2)) / self.scores.shape[2]
        gain = best - self.best
        self.best.copy_(best)
        return gain


class SupportHistory:
    """Measure ordered support in every first-episode evaluation without retaining whole trajectories."""

    fields = ("rise", "touched", "supported", "bilateral", "intervals", "lift", "peak")

    def __init__(self, count, legs, device):
        self.values = torch.zeros(count, legs, len(self.fields), device=device)
        self.mounts = self.values.new_tensor(PAD_MOUNTS)
        self.worlds = torch.arange(count, device=device)
        self.previous = torch.full_like(self.worlds, -1)
        self.foot = torch.zeros(count, device=device, dtype=torch.bool)
        self.streak = torch.zeros(count, 2, dtype=torch.long, device=device)
        self.height = self.values.new_zeros(count, SAMPLES - 1)
        self.all_streak = torch.zeros_like(self.streak)
        self.reloaded = self.values.new_zeros(count, legs)

    def observe(self, live, stage, edge, links, force, height):
        """Use the same pre-step poses and signed loads as the independent USD reconstruction."""
        leg = stage.long().clamp_max(self.values.shape[1] - 1)
        fresh = leg != self.previous
        self.previous.copy_(torch.where(live, leg, self.previous))
        active = live & (edge[:, 5] >= MIN_RISE)
        centers = pad_centers(links[:, :2], self.mounts)
        points = torch.cat((centers, links[:, 2:, :3]), dim=1)
        _, pad, foot = placements(points, edge, force)
        self.foot.copy_((self.foot & ~fresh) | foot)
        self.streak.masked_fill_(fresh[:, None], 0)
        before = (self.streak >= SAMPLES).any(1)
        # A qualifying pressure interval can continue after landing, but cannot start then.
        valid = active[:, None] & pad & (~self.foot[:, None] | (self.streak >= SAMPLES))
        self.streak.copy_(torch.where(valid, self.streak + 1, 0))
        qualified = self.streak >= SAMPLES
        loaded = qualified.any(1)
        # The first qualifying window contributes all its intervals. Adjacent windows
        # overlap, including when the other hand qualifies, so count only the last one.
        start = torch.where(before, self.height[:, -1], self.height[:, 0])
        delta = torch.where(loaded, height - start, 0.0)
        # Secondary measure. After a valid hand-first entry, also count new pressure windows
        # following foot placement. No interval between two separate presses earns any lift.
        self.all_streak.masked_fill_(fresh[:, None], 0)
        continuous = (self.all_streak >= SAMPLES).any(1)
        self.all_streak.copy_(torch.where(active[:, None] & pad, self.all_streak + 1, 0))
        any_load = (self.all_streak >= SAMPLES).any(1)
        previous = torch.where(continuous, self.height[:, -1], self.height[:, 0])
        self.height.copy_(self.height.roll(-1, dims=1))
        self.height[:, -1] = height
        row = self.values[self.worlds, leg]
        row[:, 0] = torch.where(active, edge[:, 5], row[:, 0])
        row[:, 1] = torch.maximum(row[:, 1], (valid.any(1) & ~self.foot).float())
        row[:, 2] = torch.maximum(row[:, 2], loaded.float())
        row[:, 3] = torch.maximum(row[:, 3], qualified.all(1).float())
        row[:, 4] += loaded * torch.where(before, 1, SAMPLES - 1)
        row[:, 5] += delta
        row[:, 6] = torch.maximum(row[:, 6], torch.where(active, force[:, :2].amax(1), 0.0))
        self.reloaded[self.worlds, leg] += torch.where(any_load & row[:, 2].bool(), height - previous, 0.0)
        self.values[self.worlds, leg] = row

    def export(self, task, rung, success, stable):
        return {
            "support_fields": np.array(self.fields),
            "support_values": self.values.cpu().numpy(),
            "support_lift_with_reloads": self.reloaded.cpu().numpy(),
            "support_task": task.cpu().numpy(),
            "support_rung": rung.cpu().numpy(),
            "support_last": self.previous.cpu().numpy(),
            "support_success": success.cpu().numpy(),
            "support_stable": stable.cpu().numpy(),
        }


class TrialSupport:
    """Require ordered hand use on every tall step of a stop or continue trial."""

    def __init__(self, table, count):
        self.table = table
        self.history = SupportHistory(count, 2, table.device)
        self.totals = torch.zeros(2, 4, device=table.device, dtype=torch.long)

    def prepare(self, first, goal, origin):
        """Determine required rises from the planned route, independently of how far each copy gets."""
        self.edges = self.table[torch.stack((first, goal), dim=1)]
        self.edges[:, :, :3] += origin[:, None]
        self.required = self.edges[:, :, 5] >= MIN_RISE
        self.required[:, 1] &= first != goal
        self.history.values.zero_()
        self.history.previous.fill_(-1)

    def observe(self, live, stage, links, force, height):
        """Stop accumulating evidence on the first failure, even if the world resets before scoring."""
        leg = stage.long().clamp(0, 1)
        edge = self.edges[self.history.worlds, leg]
        self.history.observe(live, leg, edge, links, force, height)

    def score(self, held):
        """Count all assigned copies by exit, including groups with zero proposed change."""
        supported = self.history.values[:, :, self.history.fields.index("supported")].bool()
        valid = (supported | ~self.required).all(1).view_as(held)
        eligible = self.required.any(1).view_as(held)
        events = torch.stack((eligible, eligible & held, eligible & valid, eligible & valid & held), dim=-1)
        self.totals += events.sum((0, 2))
        return held & valid

    def log(self):
        return {
            "fields": ["eligible", "held", "supported", "held_with_support"],
            "stop": self.totals[0].tolist(),
            "continue": self.totals[1].tolist(),
        }


class TrackingSupport:
    """Separate failure to reproduce support in tracking from failure to transfer to a course.

    Include completed episodes starting before first hand proximity on a source ascent.
    The first half of the input rows belongs to the course actor, the second to the tracker.
    """

    def __init__(self, library, tasks, count):
        self.table = library.new_zeros(tasks, 7)
        self.ids = library[:, 0].long()
        x, y, z, angle, rise, first = library[:, 3:9].unbind(1)
        self.table[self.ids] = torch.stack((x, y, z, angle.cos(), angle.sin(), rise, first), dim=1)
        self.history = SupportHistory(count, 1, library.device)
        self.stage = torch.zeros_like(self.history.previous)
        self.actor = self.stage.clone()
        self.actor[count // 2 :] = tasks
        self.totals = library.new_zeros(2 * tasks, 6)

    def observe(self, task, start, origin, links, force, height):
        """Sample just before stepping, so an episode reset cannot replace the terminal observation."""
        edge = self.table[task]
        self.valid = start < edge[:, 6]
        self.index = self.actor + task
        edge[:, :3] += origin
        self.history.observe(self.valid, self.stage, edge, links, force, height)

    def record(self, done):
        """Accumulate only finished attempts. Keep partial histories across reporting boundaries."""
        history = self.history
        _, touch, support, both, _, _, _ = history.values[:, 0].unbind(1)
        foot = history.foot.float()
        values = torch.stack((torch.ones_like(foot), touch, support, both, foot, support * foot), dim=1)
        self.totals.index_add_(0, self.index, values * (self.valid & done)[:, None])
        history.values.masked_fill_(done[:, None, None], 0.0)
        history.previous.masked_fill_(done, -1)

    def gap(self, eligible):
        """Prefer a demonstrated hand-to-foot transition the course actor still misses.

        Compare episode rates by cross multiplication. Missing cohorts and tasks
        without a hand demonstration tie at zero. Course trial outcomes are not inputs.
        """
        counts = self.totals.view(2, -1, 6)[:, eligible].long()
        student, tracker = counts.unbind(0)
        difference = tracker[:, 5] * student[:, 0] - student[:, 5] * tracker[:, 0]
        return difference.sign().float()

    def log(self):
        per_actor = self.totals.view(2, -1, 6)[:, self.ids].long().tolist()
        self.totals.zero_()
        return {
            "tasks": self.ids.tolist(),
            "fields": ["attempts", "touch", "support", "both", "foot", "support_then_foot"],
            "student": per_actor[0],
            "tracker": per_actor[1],
        }


class SupportedClearance:
    """Keep the survival delay for swing credit earned with a weight-bearing hand on the ledge.

    At payout the normal recovery check already pays for upright poses. Restore only
    the foot component it would discard. Waypoints and landing rewards never enter this queue.
    """

    def __init__(self, delay, count, device):
        if delay <= 0:
            raise ValueError("Supported clearance requires a recovery delay")
        self.pending = torch.zeros(delay, count, device=device)
        self.totals = self.pending.new_zeros(2)

    def restore(self, swing, pressing, reset, upright):
        self.pending.masked_fill_(reset[None], 0)
        due = self.pending[0]
        restored = torch.where(upright, 0.0, due)
        self.totals += torch.stack((due.sum(), restored.sum()))
        self.pending.copy_(self.pending.roll(-1, dims=0))
        self.pending[-1].copy_(torch.where(pressing & ~reset, swing, 0.0))
        return restored

    def log(self):
        due, restored = self.totals.tolist()
        self.totals.zero_()
        return {"survived": due, "restored": restored}


def progress_to_edge(forward, initial, lift):
    """Match upward and forward progress on the same ankle in the same frame.

    A kick behind the robot can clear the lip vertically. A shuffle on the lower
    level can reach it horizontally. Count only the smaller fraction per ankle.
    An ankle already above the platform footprint must stay over it to earn lift.
    """
    distance = (-initial).clamp_min(1.0e-6)
    advance = torch.where(initial < 0, (forward - initial) / distance, (forward >= 0).float())
    return torch.minimum(lift, advance).clamp(0, 1)


class FootTransfer:
    """Reward bringing an ankle up during an uninterrupted press, then loading the upper foot.

    Sample ankle heights separately at the onset of each qualified hand interval. A
    second press cannot claim the swing that happened in the gap. Repeated kicks
    only earn improvements over the highest normalized swing on this ascent.
    """

    def __init__(self, count, device, toward_edge=False):
        self.start = torch.zeros(count, 2, 2, device=device)
        self.forward = torch.zeros_like(self.start) if toward_edge else None
        self.holding = torch.zeros(count, 2, device=device, dtype=torch.bool)
        self.best = torch.zeros(count, device=device)
        self.totals = torch.zeros(2, 2, device=device)

    def step(self, ankles, edge, fresh, streak, pad, foot, assisted):
        height, rise = ankles[:, :, 2], edge[:, 5]
        self.best.masked_fill_(fresh, 0)
        self.holding &= ~fresh[:, None]
        continuing = self.holding & pad
        self.start.copy_(torch.where(self.holding[:, :, None], self.start, height[:, None]))
        delta = (height[:, None] - self.start) / rise[:, None, None].clamp_min(MIN_RISE)
        if self.forward is not None:
            offset = ankles[:, :, :2] - edge[:, None, :2]
            forward = (offset * edge[:, None, 3:5]).sum(2)
            self.forward.copy_(torch.where(self.holding[:, :, None], self.forward, forward[:, None]))
            delta = progress_to_edge(forward[:, None], self.forward, delta)
        delta = delta.amax(2)
        swing = torch.where(continuing, delta.nan_to_num().clamp(0, 1), 0.0).amax(1)
        gain = (swing - self.best).clamp_min(0)
        self.best.copy_(torch.maximum(self.best, swing))
        # The foot closes the window and clears both streaks on this sample.
        landed = continuing.any(1) & foot
        self.holding.copy_(streak >= SAMPLES)
        increments = torch.stack((gain, landed.float()), dim=1)
        if assisted is None:
            self.totals[0] += increments.sum(0)
        else:
            self.totals[0] += (increments * ~assisted[:, None]).sum(0)
            self.totals[1] += (increments * assisted[:, None]).sum(0)
        return gain + landed.float()

    def log(self, assisted):
        row = self.totals[int(assisted)]
        swing, landed = row.tolist()
        row.zero_()
        return {"swing_fraction_sum": swing, "upper_loaded": int(landed)}


class ClimbSupport:
    """Split the existing two-foot clearance budget among reaching, loading and stepping.

    A foot on the upper platform closes the window for initiating support. Track each
    hand separately. Alternating impacts cannot complete one continuous contact.
    """

    def __init__(self, table, count, delay, missed=None, match=None, transfer=False, toward_edge=False):
        self.table = table
        self.missed = missed
        self.match = match
        self.transfer = FootTransfer(count, table.device, toward_edge) if transfer else None
        self.mounts = table.new_tensor(PAD_MOUNTS)
        self.foot = torch.zeros(count, device=table.device, dtype=torch.bool)
        self.active = torch.zeros_like(self.foot)
        self.pressing = torch.zeros_like(self.foot)
        self.streak = table.new_zeros(count, 2)
        self.best = table.new_zeros(count, 4)
        self.pending = table.new_zeros(delay, count)
        self.totals = table.new_zeros(6)
        self.assisted = torch.zeros_like(self.totals)

    def step(self, frame, origin, links, force, reset, advanced, assisted=None, pelvis=None, velocity=None):
        """Return the clearance multiplier and a one-time bonus per hand before either foot lands."""
        edge = self.table[frame]
        active = (edge[:, 5] >= MIN_RISE) & ~reset
        if self.missed is not None:
            # The advanced flag belongs to the previous target. A leap over the top
            # with no detected upper foot contact must also satisfy the support order.
            skipped = advanced & self.active & (self.best[:, 2:] < 1).all(1)
        fresh = ~self.active | advanced | ~active
        self.foot &= ~fresh
        self.streak.masked_fill_(fresh[:, None], 0)
        self.best.masked_fill_(fresh[:, None], 0)
        centers = pad_centers(links[:, :2], self.mounts)
        points = torch.cat((centers, links[:, 2:, :3]), dim=1) - origin[:, None]
        reach, pad, foot = placements(points, edge, force)
        self.foot |= foot & active
        open_hand = active & ~self.foot
        self.streak.copy_(torch.where(open_hand[:, None] & pad, self.streak + 1, 0))
        now = torch.cat((reach, (self.streak / SAMPLES).clamp_max(1)), dim=1)
        now = torch.where(open_hand[:, None], now.nan_to_num(), 0.0)
        best = torch.maximum(self.best, now)
        gain = (best - self.best).sum(1) / 3
        old, new = self.best[:, 2:], best[:, 2:]
        loaded = (new == 1).any(1)
        # The same hand must have met the duration requirement before foot placement
        # and still carry an upward reaction while earning clearance credit.
        self.pressing.copy_(active & (pad & (new == 1)).any(1))
        if self.match is not None:
            state = approach_state(edge, points[:, :2], pelvis - origin, velocity)
            pushing = pad & (active & (open_hand | loaded))[:, None]
            gain = (4 / 3) * self.match.step(state, fresh, open_hand & ~loaded, pushing)
        if self.transfer is not None:
            # Replace the two independent foot bonuses on tall steps. Route this credit
            # through the same survival delay as the hands, which support a bent torso.
            gain += self.transfer.step(points[:, 2:], edge, fresh, self.streak, pad, foot, assisted) / 3
        if self.missed is not None:
            self.missed.copy_(~reset & (skipped | (self.foot & ~loaded)))
        events = torch.stack(
            (
                fresh & active,
                (best[:, :2].amax(1) > 0.8) & (self.best[:, :2].amax(1) <= 0.8),
                (new > 0).any(1) & (old == 0).all(1),
                loaded & (old < 1).all(1),
                (new == 1).all(1) & (old < 1).any(1),
                open_hand & pad.any(1),
            )
        )
        if assisted is None:
            self.totals += events.sum(1)
        else:
            self.totals += (events & ~assisted).sum(1)
            self.assisted += (events & assisted).sum(1)
        self.best.copy_(best)
        self.active.copy_(active)
        # Keep the survival delay, allowing a bent trunk during the reach and support.
        if len(self.pending):
            self.pending.masked_fill_(reset[None], 0)
            paid = self.pending[0].clone()
            self.pending.copy_(self.pending.roll(-1, dims=0))
            self.pending[-1].copy_(gain)
            gain = paid
        multiplier = 0.0 if self.transfer is not None else loaded.float() / 3
        return torch.where(active, multiplier, 1.0), gain

    def log(self, assisted=False):
        """Count new events within an interval. A leg can straddle two intervals."""
        names = ("eligible", "reached", "touched", "supported", "both", "loaded_frames")
        totals = self.assisted if assisted else self.totals
        values = dict(zip(names, totals.long().tolist(), strict=True))
        totals.zero_()
        if self.transfer is not None:
            values.update(self.transfer.log(assisted))
        return values
