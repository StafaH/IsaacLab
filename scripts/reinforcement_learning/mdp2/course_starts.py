# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Initialize short G1 practice near demonstrated hand placements on generated training ledges."""

import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
from course_support import APPROACH_FRAMES, CONTACT_LINKS, MIN_RISE, PAD_RADIUS, approach_state
from isaaclab_experimental import mdp2
from parkour_clips import link_poses


@wp.func
def _place_on_approach(
    world: int,
    joint_pos: wp.array2d(dtype=float),
    joint_vel: wp.array2d(dtype=float),
    root_link_pose_w: wp.array(dtype=wp.transformf),
    root_com_vel_w: wp.array(dtype=wp.spatial_vectorf),
    env_origins: wp.array(dtype=wp.vec3f),
    soft_joint_pos_limits: wp.array2d(dtype=wp.vec2f),
    clip_joint_pos: wp.array2d(dtype=float),
    clip_joint_vel: wp.array2d(dtype=float),
    clip_root_pose: wp.array2d(dtype=float),
    clip_root_vel: wp.array2d(dtype=float),
    placement: wp.array2d(dtype=float),
):
    # Leave the course, current target, clock and future waypoints from start_episode intact.
    frame = int(placement[world, 0]) - 1
    if frame >= 0:
        for j in range(joint_pos.shape[1]):
            limits = soft_joint_pos_limits[world, j]
            joint_pos[world, j] = wp.clamp(clip_joint_pos[frame, j], limits[0], limits[1])
            joint_vel[world, j] = clip_joint_vel[frame, j]
        pose = wp.transformf()
        for k in range(7):
            pose[k] = clip_root_pose[frame, k]
        turn = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), placement[world, 4])
        shift = wp.vec3f(placement[world, 1], placement[world, 2], placement[world, 3])
        position = wp.quat_rotate(turn, wp.transform_get_translation(pose)) + shift + env_origins[world]
        root_link_pose_w[world] = wp.transformf(position, turn * wp.transform_get_rotation(pose))
        velocity = wp.spatial_vectorf()
        for k in range(6):
            velocity[k] = clip_root_vel[frame, k]
        linear = wp.quat_rotate(turn, wp.spatial_top(velocity))
        angular = wp.quat_rotate(turn, wp.spatial_bottom(velocity))
        root_com_vel_w[world] = wp.spatial_vector(linear, angular)


def practice_event(reset):
    """An MDP2 reset event with a per-world frame and rigid transform, disabled by a zero frame code."""
    inputs = {key: reset.inputs[key] for key in ("env_origins", "soft_joint_pos_limits")}
    for key in ("clip_joint_pos", "clip_joint_vel", "clip_root_pose", "clip_root_vel"):
        inputs[key] = mdp2.term_state("events.start_episode", key)
    term = mdp2.Term(warp=_place_on_approach, state={"placement": mdp2.State(("worlds", 5), persistent=True)})
    return mdp2.Event(term, inputs=inputs, outputs=reset.outputs, commit=False)


def pad_geometry(box, pads):
    """Identify poses compatible with hand support using only the top surface of the source box."""
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    axes = np.array([[c, -s], [s, c]])
    center = np.asarray(box["centre"])
    half = np.asarray(box["size"]) / 2
    top = center[2] + half[2]
    xy = (pads[..., :2] - center[:2]) @ axes
    close = (np.abs(xy) <= half[:2] + 0.01).all(2) & (np.abs(pads[..., 2] - top - PAD_RADIUS) < 0.04)
    return axes, center, half, top, xy, close


def approach(box, slab, pads):
    """Fit a source ledge frame to the first two-hand placement on a single box."""
    axes, center, half, top, xy, close = pad_geometry(box, pads)
    if not close.all(1).any():
        return None
    first = int(close.any(1).argmax())
    if first < 2:
        return None
    midpoint = xy[close.all(1).argmax()].mean(0)
    normal = int((half[:2] - np.abs(midpoint)).argmin())
    sign = 1 if midpoint[normal] > 0 else -1
    midpoint[normal] = sign * half[normal]
    origin = center[:2] + axes @ midpoint
    inward = -sign * axes[:, normal]
    return first, (*origin, top, np.arctan2(inward[1], inward[0]), top - slab)


def reach_and_push(close, height):
    """Sample the approach at native rate and the full lifting phase at equal progress in recorded time."""
    contact = np.flatnonzero(close.any(1))
    if not len(contact) or contact[0] < APPROACH_FRAMES:
        raise ValueError("Incomplete approach to the ledge")
    # At the end of the initial reach most of the pelvis lift is still to come.
    # Ignore later standing poses once both hands have left the platform.
    peak = int(height[contact].argmax())
    if peak + 1 < APPROACH_FRAMES:
        raise ValueError("Incomplete push at the ledge")
    reach = np.arange(contact[0] - APPROACH_FRAMES, contact[0])
    push = contact[np.linspace(0, peak, APPROACH_FRAMES).round().astype(int)]
    return np.concatenate((reach, push))


def before_upper_foot(ankles, edge, first):
    """End the assisted reset window before a foot can already be on the destination."""
    x, y, z, yaw, _ = edge
    forward = (ankles[..., 0] - x) * np.cos(yaw) + (ankles[..., 1] - y) * np.sin(yaw)
    near = (forward > -0.14) & (np.abs(ankles[..., 2] - z) < 0.16)
    frames = np.flatnonzero(near.any(1))
    if not len(frames) or frames[0] <= first:
        raise ValueError("Expected a reach followed by upper foot placement")
    return int(frames[0])


def library(folder, robot_path, names, tasks, seen, *, match=False, lift=False):
    """Find ascending windows from training references only. Never infer loads from a recording."""
    from pxr import Usd, UsdGeom

    robot = Usd.Stage.Open(str(robot_path))
    mounts = []
    for name in CONTACT_LINKS[:2]:
        wrist = robot.GetDefaultPrim().GetChild(name)
        shape = wrist.GetChild("rubber_hand")
        frame, _ = UsdGeom.XformCache().ComputeRelativeTransform(shape, wrist)
        mounts.append(np.asarray(frame.ExtractTranslation()))
    candidates = []
    paths = []
    for i, name in enumerate(names):
        if not seen[i] or not name.endswith(" up"):
            continue
        clip, level, _ = name.split()
        stem = Path(folder) / f"{clip}_{level}"
        layout = json.loads(Path(f"{stem}.json").read_text())
        boxes = layout["boxes"]
        obstacles = [b for b in boxes if min(b["size"][:2]) < 3]
        if len(obstacles) != 1:
            continue
        floor = max((b["centre"][2] + b["size"][2] / 2 for b in boxes if min(b["size"][:2]) >= 3), default=0.0)
        _, start, goal, _ = tasks[i]
        rows = np.loadtxt(f"{stem}.csv", delimiter=",")[: goal - start]
        links = link_poses(robot, rows, CONTACT_LINKS if lift else CONTACT_LINKS[:2])
        pads = np.stack([p + r.apply(m) for (p, r), m in zip(links[:2], mounts, strict=True)], axis=1)
        candidate = approach(obstacles[0], floor, pads)
        if candidate:
            first, edge = candidate
            end = first - 1
            if lift:
                ankles = np.stack([p for p, _ in links[2:]], axis=1)
                end = before_upper_foot(ankles, edge, first)
            candidates.append((i, start + max(0, first - APPROACH_FRAMES), start + end, *edge, start + first))
            if match:
                if layout["fps"] != 30:
                    raise ValueError(f"Expected a 30 Hz recording for {name}")
                close = pad_geometry(obstacles[0], pads)[-1]
                window = reach_and_push(close, rows[:, 2])
                x, y, z, yaw, rise = edge
                surface = torch.tensor([x, y, z, np.cos(yaw), np.sin(yaw), rise]).expand(2 * APPROACH_FRAMES, -1)
                velocity = np.gradient(rows[:, :3], 1 / layout["fps"], axis=0)
                state = approach_state(
                    surface,
                    torch.from_numpy(pads[window]),
                    torch.from_numpy(rows[window, :3]),
                    torch.from_numpy(velocity[window]),
                )
                paths.append(state.float())
    if not candidates:
        raise ValueError("No two-hand training approaches for short practice")
    return candidates, torch.stack(paths) if paths else None


def align(source, target):
    """Align normals and front edges. Clear the higher of the two support planes by one centimeter."""
    angle = torch.atan2(target[:, 4], target[:, 3]) - source[:, 3]
    c, s = angle.cos(), angle.sin()
    x, y = source[:, 0], source[:, 1]
    dz = target[:, 2] - source[:, 2] + (source[:, 4] - target[:, 5]).clamp_min(0) + 0.01
    return torch.stack((target[:, 0] - c * x + s * y, target[:, 1] - s * x - c * y, dz, angle), dim=1)


class PracticeStarts:
    """Draw aligned reset poses for half of eligible short practices, using current clip reset shares."""

    def __init__(self, placement, library, ledges, count, full, seed, *, exits=None):
        self.output = placement[:count]
        self.library = ledges.new_tensor(library)
        self.ledges = ledges
        self.full = full
        self.rng = torch.Generator(device=ledges.device).manual_seed(seed + 4607)
        self.running = torch.zeros(count, device=ledges.device, dtype=torch.bool)
        self.totals = ledges.new_zeros(len(library))
        self.lift = torch.zeros_like(self.totals)
        self.exits = exits
        self.landing = torch.zeros_like(self.totals)
        self.on_top = torch.zeros_like(self.running)
        self.selected = torch.zeros_like(self.running, dtype=torch.long)

    def draw(self, destination, course, weights, departure=None):
        edge = self.ledges[destination]
        # Restrict the tracking distribution to climbs of similar height.
        valid = (edge[:, 5:6] - self.library[None, :, 7]).abs() <= 0.055
        prob = weights[self.library[:, 0].long()] * valid
        u = torch.rand((len(edge), len(self.library) + 2), generator=self.rng, device=edge.device)
        mass, selected = (prob / -u[:, 2:].clamp_min(1e-12).log()).max(1)
        active = course & (edge[:, 5] >= MIN_RISE) & (mass > 0) & (u[:, 0] < 0.5)
        active[: self.full] = False
        source = self.library[selected]
        frame = source[:, 1] + (u[:, 1] * (source[:, 2] - source[:, 1])).floor()
        self.output[:, 0] = torch.where(active, frame + 1, 0.0)
        self.output[:, 1:] = align(source[:, 3:8], edge)
        self.selected.copy_(selected)
        if self.exits is not None:
            # Use the other half of the draw. Keep the approach placements and all full episodes intact.
            # The root is already on top, so align the top planes regardless of the rise below them.
            prior = self.ledges[departure]
            ids = self.library[:, 0].long()
            prob = weights[ids] * (self.exits[ids] >= 0)
            mass, index = (prob / -u[:, 2:].clamp_min(1e-12).log()).max(1)
            land = course & (prior[:, 5] >= MIN_RISE) & (mass > 0) & (u[:, 0] >= 0.5)
            land[: self.full] = False
            source = self.library[index]
            transform = align(source[:, 3:8], prior)
            transform[:, 2] = prior[:, 2] - source[:, 5] + 0.01
            self.output[:, 0] = torch.where(land, self.exits[ids[index]] + 1, self.output[:, 0])
            self.output[:, 1:] = torch.where(land[:, None], transform, self.output[:, 1:])
            self.selected.copy_(torch.where(land, index, selected))
            self.on_top.copy_(land)

    def start(self, reset):
        self.running.copy_(torch.where(reset, self.output[:, 0] > 0, self.running))
        self.totals.index_add_(0, self.selected, (self.running & reset).float())
        lift = self.output[:, 0] - 1 >= self.library[self.selected, 8]
        self.lift.index_add_(0, self.selected, (self.running & reset & lift & ~self.on_top).float())
        if self.exits is not None:
            self.landing.index_add_(0, self.selected, (self.on_top & reset).float())

    def log(self):
        result = {
            "tasks": self.library[:, 0].long().tolist(),
            "resets": self.totals.long().tolist(),
            "lift_resets": self.lift.long().tolist(),
        }
        self.totals.zero_()
        self.lift.zero_()
        if self.exits is not None:
            result["landing_resets"] = self.landing.long().tolist()
            self.landing.zero_()
        return result
