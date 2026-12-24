# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check whether gradients through a learned dynamics model transfer to G1 simulation.

Run unified_parkour.sh with PROBE_DYNAMICS=1 on a separate prepared root with the 18 motion
tasks. The probe replaces policy learning. It writes one JSON report per seed. It uses no
checkpoint. Each test is an open-loop intervention from a clip reset, within the usual
contact grace period. It measures local tracking, not survival or course completion.

The two predictors share training examples, initialization and minibatches. Both predict
local geometry as an auxiliary target. Only one gets to use it as an input. The learned
models predict probe offsets recursively, unlike geometric queries in Super Visual Mimic
(arXiv:2612.23596). Short differentiable rollouts follow SuperMimic (arXiv:2610.28480).
For a related gradient transfer test see Trust What Repeats (arXiv:2611.27648).
Pass the resulting *_dynamics_full.json reports to this file to summarize each fit.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

STEPS = 6
JOINTS = 29
ROOT = 2 * JOINTS
BODY = ROOT + 9
BRANCHES = ("nominal", "geometry", "reverse", "blind", "blind_reverse", "random", "random_reverse", "repeat")
HOLDOUT = {"climb_00", "climb_15", "climb_1020", "climb_1305"}


class Predictor(nn.Module):
    """Predict local state increments from the current state and the executed joint setpoint."""

    def __init__(self, states):
        super().__init__()
        width = states.shape[-1]
        self.register_buffer("center", states.mean((0, 1)))
        self.register_buffer("scale", states.std((0, 1)).clamp_min(0.02))
        self.register_buffer("increment", states.diff(dim=1).std((0, 1)).clamp_min(0.005))
        self.register_buffer("inputs", torch.ones_like(self.scale))
        self.net = nn.Sequential(
            nn.Linear(width + JOINTS, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, width)
        ).to(states.device)

    def forward(self, state, targets):
        history = []
        for target in targets.unbind(1):
            features = (state - self.center) / self.scale * self.inputs
            residual = (target - state[:, :JOINTS]) / 0.1
            state = state + self.increment * self.net(torch.cat((features, residual), dim=1))
            history.append(state)
        return torch.stack(history, dim=1)


def fit_predictors(states, commands, updates):
    """Fit multi-step dynamics on training recordings only."""
    terrain = Predictor(states)
    blind = copy.deepcopy(terrain)
    blind.inputs[BODY:] = 0
    models = (terrain, blind)
    optimizer = torch.optim.AdamW([p for model in models for p in model.parameters()], lr=0.001)
    for _ in range(updates):
        ids = torch.randint(len(states), (1024,), device=states.device)
        target, control = states[ids], commands[ids]
        loss = 0
        for model in models:
            error = model(target[:, 0], control) - target[:, 1:]
            loss = loss + (error / model.scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(terrain.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(blind.parameters(), 1.0)
        optimizer.step()
    return terrain.requires_grad_(False), blind.requires_grad_(False)


def step_size(direction):
    """Keep the RMS change at 0.025 radians across all six joint commands in a branch."""
    return 0.025 * direction / direction.square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1.0e-12)


def interventions(models, initial, command, reference):
    """Differentiate tracking error through each frozen predictor. Make matched positive and negative controls."""
    action = command.detach().requires_grad_(True)
    changes = []
    for model in models:
        prediction = model(initial, action)
        cost = (prediction[:, :, :BODY] - reference).square().sum()
        (gradient,) = torch.autograd.grad(cost, action)
        changes.append(step_size(-gradient))
    terrain, blind = changes
    random = step_size(torch.randn_like(action))
    zero = torch.zeros_like(action)
    steps = torch.stack((zero, terrain, -terrain, blind, -blind, random, -random, zero), dim=1)
    return command[:, None] + steps


def evidence(states, reference, loads, done, proposed):
    """Separate the leg and root errors from total tracking so arm improvements cannot hide bad contacts."""
    error = (states[..., :BODY] - reference[:, None]).square()
    legs = torch.cat((error[..., :12], error[..., JOINTS : JOINTS + 12]), dim=-1)
    loaded = loads[:, 0] > 40
    return {
        "body": error.mean((-2, -1)),
        "legs": legs.mean((-2, -1)),
        "root": error[..., ROOT:].mean((-2, -1)),
        "peak_foot_n": loads.amax((-2, -1)),
        "new_support": ((~loaded[:, :-1]) & loaded[:, 1:]).any((-2, -1)),
        "terminated": done,
        "predicted": proposed,
    }


def split_frames(tasks, names, eligible):
    """Keep both directions of each source together and discard windows that could cross the end of a task."""
    train, test = [], []
    for task, (name, use) in enumerate(zip(names, eligible.tolist(), strict=True)):
        if not use:
            continue
        _, first, _, end = tasks[task].tolist()
        group = test if name.split()[0] in HOLDOUT else train
        group.extend((task, frame) for frame in range(first, end - STEPS))
    if not train or not test:
        raise ValueError("The G1 dynamics probe requires separate training and test motions")
    return [torch.tensor(group, device=tasks.device) for group in (train, test)]


def collect(train, count, reset, simulate, future, batches):
    """Roll out noisy joint commands with velocity compensation. No policy or demonstrations of actions are needed."""
    examples = []
    for _ in range(batches):
        sample = train[torch.randint(len(train), (count,), device=train.device)]
        initial = reset(sample)
        target = future(sample)
        nominal = target[..., :JOINTS] + target[..., JOINTS:ROOT]
        command = nominal + 0.08 * torch.randn_like(nominal) + 0.05 * torch.randn_like(nominal[:, :1])
        states, _, done = simulate(command)
        examples.append((torch.cat((initial[:, None], states), dim=1), command, ~done))
    states, control, valid = (torch.cat(group) for group in zip(*examples, strict=True))
    return states[valid], control[valid]


def evaluate(test, count, reset, simulate, future, models):
    """Use identical starts, including a duplicate nominal rollout to check solver repeatability."""
    n = len(BRANCHES)
    if count % n:
        raise ValueError(f"Expected the total number of worlds to be divisible by {n}")
    rows = []
    for chunk in test.split(count // n):
        idx = chunk[torch.arange(count // n, device=test.device) % len(chunk)]
        initial = reset(idx.repeat_interleave(n, dim=0)).unflatten(0, (-1, n))
        if not torch.allclose(initial, initial[:, :1].expand_as(initial), atol=1.0e-5, rtol=0):
            raise RuntimeError("Paired branches must begin at the same robot state")
        reference = future(idx)
        nominal = reference[..., :JOINTS] + reference[..., JOINTS:ROOT]
        branches = interventions(models, initial[:, 0], nominal, reference)
        predicted = []
        for model in models:
            state = model(initial.flatten(0, 1), branches.flatten(0, 1)).unflatten(0, (-1, n))
            predicted.append((state[..., :BODY] - reference[:, None]).square().mean((-2, -1)))
        states, loads, done = simulate(branches.flatten(0, 1))
        values = evidence(
            states.unflatten(0, (-1, n)),
            reference,
            loads.unflatten(0, (-1, n)),
            done.unflatten(0, (-1, n)),
            torch.stack(predicted, dim=1),
        )
        rows.append({key: value[: len(chunk)] for key, value in values.items()})
    return {key: torch.cat([row[key] for row in rows]).tolist() for key in rows[0]}


def run_probe(tasks, names, eligible, count, reset, simulate, reference, *, smoke=False):
    """Test the effect of imagined action changes in a real simulator on motion sources withheld from model fitting."""
    train, test = split_frames(tasks, names, eligible)
    offsets = torch.arange(1, STEPS + 1, device=tasks.device)

    def future(sample):
        return reference[sample[:, 1:2] + offsets]

    batches, updates = (2, 3) if smoke else (32, 1200)
    states, commands = collect(train, count, reset, simulate, future, batches)
    models = fit_predictors(states, commands, updates)
    report = {
        "branches": BRANCHES,
        "updates": updates,
        "training_sources": sorted({names[i].split()[0] for i in train[:, 0].unique().tolist()}),
        "windows": len(states),
        "dropped": batches * count - len(states),
        "test_tasks": [names[i] for i in test[:, 0].tolist()],
        "test_frames": test[:, 1].tolist(),
        **evaluate(test, count, reset, simulate, future, models),
    }
    return report, models[0]


def summarize(report):
    """Return descriptive paired changes on complete branches. Adjacent test windows overlap."""
    if tuple(report["branches"]) != BRANCHES or report["args"]["probe_dynamics"] != "full":
        raise ValueError("Expected the complete matched intervention protocol")
    if HOLDOUT.intersection(report["training_sources"]):
        raise ValueError("Test source in predictor fit")
    if {name.split()[0] for name in report["test_tasks"]} != HOLDOUT:
        raise ValueError("Unexpected dynamics test sources")
    done = torch.tensor(report["terminated"]).any(1)
    support = torch.tensor(report["new_support"])
    results = {"incomplete": int(done.sum())}
    for label, mask in (("all", ~done), ("new_support", ~done & support), ("other", ~done & ~support)):
        if not mask.any():
            continue
        subset = {"windows": int(mask.sum())}
        for metric in ("body", "legs", "root", "peak_foot_n"):
            values = torch.tensor(report[metric], dtype=torch.float64)[mask]
            if values.shape[1] != len(BRANCHES) or not values.isfinite().all():
                raise ValueError(f"Invalid measurements for {metric}")
            baseline = values[:, 0].mean()
            if baseline <= 0:
                raise ValueError(f"Cannot normalize {metric} by zero")
            subset[metric] = {
                "nominal": float(baseline),
                "change_pct": dict(zip(BRANCHES, (100 * (values.mean(0) / baseline - 1)).tolist(), strict=True)),
                "geometry_beats_nominal": float((values[:, 1] < values[:, 0]).double().mean()),
                "geometry_beats_reverse": float((values[:, 1] < values[:, 2]).double().mean()),
            }
        results[label] = subset
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(path): summarize(json.loads(path.read_text())) for path in args.reports}, indent=2))
