# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Does a local tracking correction help the same robot stop after a drop and continue into another climb?

This diagnostic replays an unmodified frozen policy up to the edge on training-excluded
development layouts. Eight copies start from the same captured pose and velocity. Each
gets the original six absolute PD targets, with or without one model-based change. All
commands thereafter are closed-loop. This tests interventions, not deployable control.

Provide development courses 8200 to 8223 in the 18-task motion directory. Run
unified_parkour.sh with PROBE_DYNAMICS=full, EXIT_ACTOR set to a frozen checkpoint
and EXIT_DISTANCE=0.3 or 0.9. Use separate output roots per actor. Pass the resulting
JSON files to this script for layout-balanced effects. Recorded states include only
approaches reaching the edge and staying in the descent for the whole command window.
Solver history is reset. The duplicate nominal branches measure outcome variability.
"""

import argparse
import json
from pathlib import Path

import torch
from probe_motion_dynamics import BODY, STEPS, step_size

BRANCHES = ("nominal", "gradient", "opposite", "repeat")


def descent_windows(tasks, eligible, reference):
    """Find all short windows in the eligible descent tasks, without crossing a recording boundary."""
    frames = [torch.arange(first, end - STEPS, device=tasks.device) for _, first, _, end in tasks[eligible].tolist()]
    if not frames:
        raise ValueError("The exit experiment needs descent references")
    index = torch.cat(frames).unique()
    return index, reference[index[:, None] + torch.arange(STEPS + 1, device=tasks.device)]


def corrections(model, state, nominal, candidates):
    """Match only the initial state, then use consecutive frames of that same motion as supervision."""
    idx = torch.cdist(state[:, :BODY], candidates[:, 0]).argmin(1)
    future = candidates[idx, 1:]
    with torch.enable_grad():
        actions = nominal.detach().requires_grad_(True)
        loss = (model(state, actions)[:, :, :BODY] - future).square().sum()
        (gradient,) = torch.autograd.grad(loss, actions)
    change = step_size(-gradient)
    branch = torch.stack((nominal, nominal + change, nominal - change, nominal), dim=1)
    return branch.repeat(1, 2, 1, 1).flatten(0, 1), future, idx


@torch.no_grad()
def capture(env, actor, robot, stage, read, edge, forward, scale, ema):
    """Keep the first approach within 20 cm of the far edge and record six pre-switch controls."""
    count = len(edge)
    device = edge.device
    data = robot.data
    obs = env.reset()[0]["policy"]
    live = torch.ones(count, device=device, dtype=torch.bool)
    start = torch.full((count,), -1, device=device, dtype=torch.long)
    valid = live.clone()
    snapshots = {}
    controls = []
    for t in range(210):
        pose = data.root_link_pose_w.torch
        near = ((pose[:, :2] - edge) * forward).sum(1) >= -0.2
        at_edge = live & (start < 0) & (stage == 1) & near
        start.masked_fill_(at_edge, t)
        active = (start >= 0) & (t < start + STEPS)
        valid &= ~active | (live & (stage == 1))
        for key, tensor in (
            ("pose", pose),
            ("twist", data.root_com_vel_w.torch),
            ("joints", data.joint_pos.torch),
            ("velocity", data.joint_vel.torch),
            ("state", read()),
        ):
            if t == 0:
                snapshots[key] = torch.zeros_like(tensor)
            snapshots[key].copy_(torch.where(at_edge[:, None], tensor, snapshots[key]))
        action = actor(obs) * scale
        target = action if not controls else torch.lerp(controls[-1], action, ema)
        controls.append(target)
        obs, _, terminated, truncated, _ = env.step(target)
        obs = obs["policy"]
        live &= ~(terminated | truncated)
        valid &= ~active | live
    valid &= (start >= 0) & (start + STEPS <= len(controls))
    return start, valid, snapshots, torch.stack(controls)


def balanced_indices(valid, layouts, capacity):
    """Select the same maximum number of approaches per layout, ignoring padding in the reported outcomes."""
    width = capacity // layouts
    if width < 1:
        raise ValueError("Too few worlds for all exit layouts")
    order = torch.arange(len(valid), device=valid.device)
    selected = torch.where(valid, order, len(valid))[: len(valid) // layouts * layouts].reshape(-1, layouts)
    chosen = selected.sort(dim=0).values[:width].flatten()
    chosen = chosen[chosen < len(valid)]
    if not len(chosen):
        raise ValueError("No pre-switch approaches reached the edge")
    return chosen[torch.arange(capacity, device=valid.device) % len(chosen)], len(chosen)


def restore(env, robot, snapshots, chosen, copies):
    """Restore generalized state. Recorded absolute commands cover the filter history during the intervention."""
    env.reset()
    rows = chosen.repeat_interleave(copies)
    ids = torch.arange(len(rows), device=rows.device)
    robot.write_root_link_pose_to_sim_index(root_pose=snapshots["pose"][rows], env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=snapshots["twist"][rows], env_ids=ids)
    robot.write_joint_state_to_sim_index(
        position=snapshots["joints"][rows], velocity=snapshots["velocity"][rows], env_ids=ids
    )
    data = robot.data
    for key, tensor in (
        ("pose", data.root_link_pose_w.torch),
        ("twist", data.root_com_vel_w.torch),
        ("joints", data.joint_pos.torch),
        ("velocity", data.joint_vel.torch),
    ):
        if not torch.allclose(tensor, snapshots[key][rows], rtol=0, atol=1.0e-5):
            raise RuntimeError(f"Failed to restore {key}")


@torch.no_grad()
def outcomes(env, actor, robot, stage, read, commands, target, landing, default, scale, ema):
    """Measure the immediate correction separately from braking and clearing the following ascent."""
    count, device = len(commands), commands.device
    lost = torch.zeros(count, device=device, dtype=torch.bool)
    first = torch.full((count,), -1, device=device, dtype=torch.long)
    held = torch.zeros_like(first)
    best = held.clone()
    continued = lost.clone()
    error = torch.zeros(count, device=device)
    interrupted = lost.clone()
    obs = None
    action = commands[:, 0] - default
    for t in range(240):
        if t < STEPS:
            action = commands[:, t] - default
        else:
            action = torch.lerp(action, actor(obs["policy"]) * scale, ema)
        obs, _, terminated, truncated, _ = env.step(action)
        lost |= terminated | truncated
        if t < STEPS:
            interrupted |= lost
            error += (read()[:, :BODY] - target[:, t]).square().mean(1) / STEPS
        pose = robot.data.root_link_pose_w.torch
        diff = pose[:, :3] - landing
        upright = pose[:, 3:5].square().sum(1) < 0.05
        near = (diff[:, :2].norm(dim=1) < 0.30) & (diff[:, 2].abs() < 0.15)
        held = (held + 1) * (~lost & upright & near)
        best = torch.maximum(best, held)
        first.masked_fill_((first < 0) & ~lost & (stage >= 2), t)
        continued |= ~lost & (first >= 0) & (t - first >= 30) & upright
    return {
        "tracking_error": error,
        "interrupted": interrupted,
        "held_once": best >= 30,
        "stopped": held >= 30,
        "continued": continued,
        "survived": ~lost,
    }


def summarize_exits(report):
    """Average branches within each layout first. Retain every failure for task outcomes."""
    data = report["exits"]
    if report["args"]["probe_dynamics"] != "full" or tuple(data["branches"]) != BRANCHES:
        raise ValueError("Expected a complete four-branch intervention per exit")
    layout = torch.tensor(data["layouts"])
    interrupted = torch.tensor(data["interrupted"]).any((1, 2))
    error = torch.tensor(data["tracking_error"], dtype=torch.float64)
    groups = layout.unique()
    result = {
        "approaches": data["approaches"],
        "eligible": data["eligible"],
        "tested": len(layout),
        "interrupted": int(interrupted.sum()),
        "layouts": groups.tolist(),
    }
    for key, exit_id in (("stopped", 0), ("continued", 1)):
        success = torch.tensor(data[key], dtype=torch.float64)[:, exit_id]
        rates = torch.stack([success[layout == i].mean(0) for i in groups])
        baseline = (rates[:, 0] + rates[:, 3]) / 2
        effect = rates[:, 1] - baseline
        result[key] = {
            "nominal": float(baseline.mean()),
            "gradient": float(rates[:, 1].mean()),
            "opposite": float(rates[:, 2].mean()),
            "effect_by_layout": effect.tolist(),
            "effect": float(effect.mean()),
            "repeat_disagreement": float((success[:, 0] != success[:, 3]).double().mean()),
        }
    # Compute tracking error only where no branch reset during the intervention.
    if (~interrupted).any():
        valid = error[~interrupted].mean((0, 1))
        result["relative_tracking_error"] = (valid / ((valid[0] + valid[3]) / 2)).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(path): summarize_exits(json.loads(path.read_text())) for path in args.reports}, indent=2))
