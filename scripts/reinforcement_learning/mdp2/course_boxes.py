# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Solid Newton colliders for the G1 parkour courses."""

import json

import numpy as np

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg


def course_boxes(terrain, origins: np.ndarray):
    """Yield world-space boxes once per distinct tile of the compact clip terrain."""
    if origins.shape != (terrain.num_rows, len(terrain.sub_terrains), 3):
        raise ValueError("Expected one terrain column per clip and one row per level")
    seen = set()
    for col, clip in enumerate(terrain.sub_terrains.values()):
        for center, path in zip(origins[:, col], clip.files, strict=True):
            # CompactTerrainGenerator co-locates courses with identical geometry.
            if tuple(center) in seen:
                continue
            seen.add(tuple(center))
            with open(path) as file:
                boxes = json.load(file)["boxes"]
            for box in boxes:
                yield center + box["centre"], box["size"], box["yaw"]
    # The horizontal plane underneath the tiles needs a solid backing as well.
    # Cover the playable area with a single box to avoid seams at tile boundaries.
    half = np.abs(origins[:, :, :2]).max() + max(terrain.size) + 1.0
    yield (0.0, 0.0, -0.25), (2.0 * half, 2.0 * half, 0.5), 0.0


class SolidCourseTerrain(TerrainImporter):
    """Keep the generated visual mesh and replace its collision surface with the recorded boxes.

    The G1 has 5 mm sole spheres. A fast landing can carry the center through a triangle, losing
    support even when a foot is inside the obstacle. A box supplies an interior distance as well.
    """

    def __init__(self, cfg: TerrainImporterCfg):
        super().__init__(cfg)
        stage = get_current_stage()
        root = self.terrain_prim_paths[-1]
        (mesh,) = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.HasAPI(UsdPhysics.CollisionAPI)]
        material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")
        if not material:
            raise ValueError("The parkour terrain requires a physics material")
        UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr().Set(False)
        mesh.RemoveAPI(UsdPhysics.CollisionAPI)
        boxes = course_boxes(self.cfg.terrain_generator, self.terrain_origins.cpu().numpy())
        for index, (center, size, yaw) in enumerate(boxes):
            box = UsdGeom.Cube.Define(stage, f"{root}/solid_{index}")
            box.CreateSizeAttr(1.0)
            box.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
            box.AddRotateZOp().Set(float(np.degrees(yaw)))
            box.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
            UsdPhysics.CollisionAPI.Apply(box.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(box.GetPrim()).Bind(material, materialPurpose="physics")
            box.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
