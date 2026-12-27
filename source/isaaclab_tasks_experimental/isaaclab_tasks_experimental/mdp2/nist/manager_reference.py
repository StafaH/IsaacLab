# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The manager-based NIST task's reset terms, run unchanged on an MDP2 scene.

The MDP2 reset state generators run these terms, so that the reset states are drawn as the manager-based task's are.
They read only a few parts of their environment: its scene, its simulation, and the assembly variant context and
collision analyzers they look up through it. :class:`SceneEnv` provides those parts for a scene.
"""

from __future__ import annotations

import copy
import weakref
from types import SimpleNamespace
from typing import Any

from isaaclab.managers import EventTermCfg, ManagerBase, SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.utils.collision_analyzer import CollisionAnalyzer
from isaaclab_tasks.contrib.nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from isaaclab_tasks.utils import resolve_presets

DECIMATION = 4
"""The physics steps of a control step of the task."""


class Resolver(ManagerBase):
    """A manager without terms, which resolves a term's scene entities and builds its class-based terms, nested terms
    included, as the manager-based event manager does."""

    @property
    def active_terms(self) -> list[str]:
        return []

    def _prepare_terms(self) -> None:
        pass

    def build(self, name: str, cfg: EventTermCfg) -> EventTermCfg:
        cfg = resolve_presets(copy.deepcopy(cfg), selected=("newton_mjwarp",))
        self._process_term_cfg_at_play(name, cfg)
        self._finalize_scene_entities()
        return cfg


class SceneEnv:
    """The parts of a manager-based environment that the variant task's reset terms read, for a scene."""

    def __init__(self, scene: InteractiveScene, sim: SimulationContext | None = None):
        self.scene = scene
        self.sim = sim
        self.num_envs: int = scene.num_envs
        self.device: str = scene.device
        # The settling of a drop steps the simulation by the control step of the manager-based task.
        self.cfg = SimpleNamespace(decimation=DECIMATION)
        self.step_dt: float = sim.get_physics_dt() * DECIMATION if sim is not None else 0.0
        # The terms find the variant context as an event term's function.
        self.event_manager = self
        variants = EventTermCfg(
            func=AssemblyVariantContext,
            params={
                "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
                "held_asset_cfg": SceneEntityCfg("held_asset"),
                "variant_names": ASSEMBLY_VARIANT_NAMES,
            },
        )
        variants.func = AssemblyVariantContext(variants, self)
        self._terms = {"assembly_variants": variants}
        self._collision: dict[str, CollisionAnalyzerCfg] = {}
        self._resolver = Resolver(None, self)
        self.drawn_valid = None

    def build(self, name: str, cfg: EventTermCfg) -> EventTermCfg:
        """A copy of the manager-based term ``cfg`` with its entities resolved and its class-based terms built."""
        return self._resolver.build(name, cfg)

    def get_term_cfg(self, name: str) -> EventTermCfg:
        return self._terms[name]

    @property
    def variants(self) -> AssemblyVariantContext:
        """The assembly variant context of the scene."""
        return self._terms["assembly_variants"].func

    def collision(self, cfg: CollisionAnalyzerCfg) -> CollisionAnalyzerCfg:
        """``cfg`` with its analyzer as its function, as the manager-based terms take it. Each is built once for the
        scene: the generators share them, as sampling their point clouds takes seconds."""
        key = repr(cfg)
        if key not in self._collision:
            self._collision[key] = cfg.replace(func=CollisionAnalyzer(cfg, self))
        return self._collision[key]

    def term(self, cls: type, **params: Any) -> Any:
        """A class-based manager term built with ``params``."""
        return cls(EventTermCfg(func=cls, params=params), self)


SCENE_ENVS: weakref.WeakKeyDictionary[InteractiveScene, SceneEnv] = weakref.WeakKeyDictionary()


def scene_env(scene: InteractiveScene, sim: SimulationContext | None = None) -> SceneEnv:
    """The :class:`SceneEnv` of a scene, shared by all its terms."""
    if scene not in SCENE_ENVS:
        SCENE_ENVS[scene] = SceneEnv(scene, sim)
    return SCENE_ENVS[scene]
