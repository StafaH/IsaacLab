# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reset state generators of the MDP2 NIST task: a task per reset strategy of the manager-based task.

Each generator draws a scene with the manager-based task's own reset terms, run on the MDP2 scene through
:mod:`.manager_reference`, and rejects what the manager-based reset accumulator does not accept. Those terms are Python
hooks that read and write the simulation: they run between CUDA graphs, once, to fill the bank of reset states before
the training starts, and no step or reset of the task runs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab.managers import EventTermCfg

from isaaclab_tasks.contrib.nist import nist_reset_env_cfg as manager_resets
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES

from .manager_reference import scene_env

# The reset strategies, in the order of the manager-based task's choice, which labels its reset states.
STRATEGIES = tuple(manager_resets.SCENE_RESET.params["terms"]["reset_strategies"].params["terms"])

# The scene reset that every strategy shares, and the acceptance of the manager-based reset accumulator.
SCENE_TERMS = {
    name: term
    for name, term in manager_resets.SCENE_RESET.params["terms"].items()
    if name not in ("select_assembly", "reset_strategies")
}
ACCEPTANCE = manager_resets.VARIANT_ACCUMULATOR_RESET.params["acceptance_conditions"]

robot = mdp2.Entity("robot")
board = mdp2.Entity("nistboard")
fixed = mdp2.Entity("fixed_asset")
held = mdp2.Entity("held_asset")


def init_strategy(ctx: mdp2.TermContext, *, strategy: str, **_: Any) -> None:
    env = scene_env(ctx.scene_data.scene, ctx.scene_data.sim)
    strategies = manager_resets.SCENE_RESET.params["terms"]["reset_strategies"].params["terms"]
    terms = {**SCENE_TERMS, strategy: strategies[strategy]}
    chain = EventTermCfg(func=manager_resets.mdp.ChainedResetTerms, mode="reset", params={"terms": terms})
    ctx.cache["env"] = env
    ctx.cache["chain"] = env.build(f"generator.{strategy}", chain)
    ctx.cache["rolls"] = 0


def draw_strategy_torch(mask: torch.Tensor, cache: dict[str, Any], **_: Any) -> None:
    """Select an assembly in every world, in turn so that each gets as many, and draw the strategy's scene."""
    env, chain = cache["env"], cache["chain"]
    worlds = torch.arange(env.num_envs, device=env.device)
    ids = worlds[mask]
    variants = env.variants
    variants.prepare(((worlds + cache["rolls"]) % len(ASSEMBLY_VARIANT_NAMES)).int())
    cache["rolls"] += 1
    variants.select(ids)
    chain.func(env, ids, **chain.params)
    env.drawn_valid = chain.func.is_valid.clone()


draw_strategy = mdp2.Term(torch=draw_strategy_torch, init=init_strategy, capturable=False)
"""Draw a scene as the manager-based reset of ``strategy`` does, at the worlds of the mask. It selects the same assembly
for the fixed and held assets, from the ones that each world's turn gives."""


def init_acceptance(ctx: mdp2.TermContext, **_: Any) -> None:
    env = scene_env(ctx.scene_data.scene, ctx.scene_data.sim)
    ctx.cache["env"] = env
    ctx.cache["acceptance"] = {name: env.build(f"acceptance.{name}", cfg) for name, cfg in ACCEPTANCE.items()}


def unaccepted_torch(cache: dict[str, Any], **_: Any) -> torch.Tensor:
    env = cache["env"]
    ids = torch.arange(env.num_envs, device=env.device)
    accepted = env.drawn_valid.clone()
    for condition in cache["acceptance"].values():
        accepted &= condition.func(env, ids, **condition.params)
    return ~accepted


unaccepted = mdp2.Term(torch=unaccepted_torch, init=init_acceptance, capturable=False)
"""Whether the manager-based reset accumulator would reject the drawn scene: the strategy reported it invalid, the
held asset collides with the fixed asset, the robot, the board, or the table, the robot collides with the table, the
board, or the fixed asset, or the held asset is out of bounds."""


@wp.func
def constant_warp(world: int, command: wp.array(dtype=float), value: float):
    command[world] = value


constant = mdp2.Term(warp=constant_warp, shape=("worlds",))
"""A command that holds ``value``, such as the label of a generator's reset strategy."""


def generator_task(strategy: str) -> mdp2.TaskCfg:
    """The generator of ``strategy``, whose label is its index in :data:`STRATEGIES`."""
    return mdp2.TaskCfg(
        commands={"reset_label": mdp2.Command(constant, params={"value": float(STRATEGIES.index(strategy))})},
        events={
            "draw": mdp2.Event(
                draw_strategy,
                params={"strategy": strategy},
            )
        },
        terminations={"unaccepted": mdp2.Termination(unaccepted)},
    )


@dataclass
class CachedStates:
    """Harvest ``source`` once and keep its states in a file that later runs load, if they have too few worlds.

    Some strategies accept one proposal in about 1e5 for some assemblies. Thousands of worlds fill that in seconds, and
    a few, such as Isaac Lab Studio's, would take much longer. Delete the file to harvest again, such as after changing
    the scene or the strategies.
    """

    source: mdp.FromSources
    path: Path

    def __call__(self, ctx: mdp2.TermContext, groups: torch.Tensor | None) -> dict[str, torch.Tensor]:
        if self.path.exists():
            return mdp.FromFile(self.path)(ctx, groups)
        states = self.source(ctx, groups)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        partial = self.path.with_suffix(".tmp")
        torch.save({"states": states, "groups": groups, "labels": ctx.cache.get("group_labels")}, partial)
        partial.replace(self.path)
        return states
