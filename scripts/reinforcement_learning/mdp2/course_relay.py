# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged, frozen two-controller diagnostic for transfer from isolated climbs.

Only actor inputs change. Root states, action filters, physical contacts, waypoint tests and deadlines belong
to the original continuous course. No controller receives a motion reference. Masking the scan is a separate
counterfactual for measuring dependence on the back edge of the shallow source box.
"""

import math

import torch
from course_support import MIN_RISE

# Slab, depth and approximate terminal pose of the two training climbs at z0.8.
SOURCE_SLAB = 0.05932584
SOURCE_DEPTH = 0.70449


def heading_command(delta, heading, height, turn):
    """Express a world-space displacement and relative turn as the five MDP2 goal columns."""
    x, y = delta.unbind(1)
    c, s = heading.cos(), heading.sin()
    return torch.stack((c * x + s * y, c * y - s * x, height, turn.cos(), turn.sin()), dim=1)


class LedgeRelay:
    """Select a controller per evaluation world, optionally braking on entry or standing before release."""

    def __init__(self, count, device, columns, *, command, brake, stand, mask, arrival_radius=None):
        self.columns = columns
        self.command, self.brake, self.stand, self.mask = command, brake, stand, mask
        self.active = torch.zeros(count, dtype=torch.bool, device=device)
        self.arrival_radius = arrival_radius
        self.waiting = torch.zeros(count, device=device)
        self.frame = torch.zeros(count, device=device)
        self.edge = torch.zeros(count, 6, device=device)
        self.dwell = torch.zeros(count, device=device)
        if mask:
            scan = columns["height_scan"]
            if scan.stop - scan.start != 21 * 13:
                raise ValueError("Depth masking assumes the 2.0 by 1.2 m G1 grid at 10 cm spacing")
            x = torch.linspace(-1, 1, 21, device=device)
            y = torch.linspace(-0.6, 0.6, 13, device=device)
            self.grid = tuple(t.flatten() for t in torch.meshgrid(x, y, indexing="xy"))

    def inputs(self, obs, root, velocity, frame, edge, fresh):
        """Return masks and inputs for the independent ledge policy and the walker's approach command."""
        live = self.active & ~fresh
        if self.stand:
            # Crossing the waypoint radius may precede stable foot support on the upper surface.
            ready = (root[:, 2] - self.edge[:, 2] > 0.71) & (root[:, 3:5].square().sum(1) < 0.03)
            self.dwell.copy_(torch.where(live & ready, self.dwell + 1, 0.0))
            retain = live & (frame != self.frame) & (self.dwell < 6)
            edge = torch.where(retain[:, None], self.edge, edge)
            frame = torch.where(retain, self.frame, frame)

        x, y, z, w = root[:, 3:7].unbind(1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        normal = edge[:, 3:5]
        turn = torch.atan2(normal[:, 1], normal[:, 0]) - heading
        delta = edge[:, :2] - root[:, :2]
        distance = (delta * normal).sum(1)
        top = edge[:, 2] - root[:, 2]
        lower = top - edge[:, 5]
        tall = edge[:, 5] >= MIN_RISE

        # The last three columns predict the next leg. Only the walker was trained with this preview.
        climb = obs[:, :-3].clone()
        climb[:, self.columns["root_height"]] = (SOURCE_SLAB - lower)[:, None]
        goal = self.columns["goal"]
        if self.command != "course":
            yaw = turn + math.pi / 2 if self.command == "turn" else turn
            climb[:, goal] = heading_command(delta + 0.30 * normal, heading, top + 0.79, yaw)
        if self.mask:
            gx, gy = self.grid
            depth = gx * turn.cos()[:, None] + gy * turn.sin()[:, None] - distance[:, None]
            scan = self.columns["height_scan"]
            climb[:, scan] = torch.where(depth > SOURCE_DEPTH, (-lower - 0.8)[:, None], climb[:, scan])

        walk = obs
        enter = distance <= 1.25
        if self.brake:
            speed = (velocity[:, :2] * normal).sum(1)
            arrived = ((distance < 1.18) & (speed < 0.45)) | (distance < 0.75)
            approach = delta - 1.05 * normal
            if self.arrival_radius is not None:
                # The walker can settle inside its goal radius without reaching the switch plane.
                near = torch.linalg.vector_norm(approach, dim=1) < self.arrival_radius
                slow = torch.linalg.vector_norm(velocity[:, :2], dim=1) < 0.45
                waiting = near & slow & tall & ~fresh & (frame == self.frame)
                self.waiting.copy_(torch.where(waiting, self.waiting + 1, 0.0))
                arrived |= self.waiting >= 6
            enter = arrived | (live & (frame == self.frame))
            walk = obs.clone()
            walk[:, goal] = heading_command(approach, heading, lower + 0.78, turn + 0.17)
            walk[:, -3:] = 0.0

        self.frame.copy_(frame)
        self.edge.copy_(edge)
        self.active.copy_(tall & enter)
        return self.active, climb, tall & self.brake, walk
