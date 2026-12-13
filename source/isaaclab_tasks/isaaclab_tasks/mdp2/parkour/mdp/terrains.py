# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Terrain of the parkour task: the boxes that a clip was recorded on."""

from __future__ import annotations

import json
from dataclasses import MISSING

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg, TerrainGenerator
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass


def clip_boxes_terrain(difficulty: float, cfg: ClipBoxesTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Return a ground plane with the boxes of a level of a clip around its centre, and the centre."""
    level = min(int(difficulty * len(cfg.files)), len(cfg.files) - 1)
    with open(cfg.files[level]) as file:
        boxes = json.load(file)["boxes"]
    centre = np.array([0.5 * cfg.size[0], 0.5 * cfg.size[1], 0.0])
    meshes = [make_plane(cfg.size, 0.0, center_zero=False)]
    for box in boxes:
        transform = trimesh.transformations.rotation_matrix(box["yaw"], [0.0, 0.0, 1.0])
        transform[:3, 3] = centre + np.array(box["centre"])
        meshes.append(trimesh.creation.box(box["size"], transform))
    return meshes, centre


@configclass
class ClipBoxesTerrainCfg(SubTerrainBaseCfg):
    """A ground plane with the boxes of a clip, which a row of the terrain scales in height."""

    function = clip_boxes_terrain
    files: tuple[str, ...] = MISSING
    """Files with the boxes of the clip, one per level, as ``convert_omniretarget.py`` writes them."""


class CompactTerrainGenerator(TerrainGenerator):
    """A curriculum terrain whose tiles fill a square around the origin, nearest first, sharing identical tiles.

    Tile ``(row, col)`` keeps its place in :attr:`terrain_origins`, but its mesh goes to the free place of a square
    grid nearest the origin, in the order of the columns, a row after the other; a tile whose mesh equals an earlier
    one (say, a course on the boxes of a clip) takes that tile's origin and adds no mesh. Every world simulates in one
    frame, and a G1 tracks its clips the worse the farther its tile is from the origin: a frozen tracker that loses
    8 % of its episodes on a tile 12 m out loses 10 % at 24 m, 22-33 % at 48 m and 69-81 % at 204 m.
    """

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        if not hasattr(self, "_places"):
            rows, cols = self.cfg.num_rows, self.cfg.num_cols
            side = int(np.ceil(np.sqrt(rows * cols))) | 1
            cells = [(i - side // 2, j - side // 2) for i in range(side) for j in range(side)]
            self._places = sorted(cells, key=lambda cell: (max(abs(cell[0]), abs(cell[1])), np.hypot(*cell)))
            self._tiles = {}
        # Keyed by the set of its vertices: the same boxes in another order make the same tile.
        vertices = np.round(mesh.vertices, 4)
        key = hash(vertices[np.lexsort(vertices.T[::-1])].tobytes())
        if key not in self._tiles:
            i, j = self._places[len(self._tiles)]
            # The place in the square, less the shift by which the base class centres its strip afterwards.
            transform = np.eye(4)
            transform[0, -1] = (i - 0.5) * self.cfg.size[0] + 0.5 * self.cfg.num_rows * self.cfg.size[0]
            transform[1, -1] = (j - 0.5) * self.cfg.size[1] + 0.5 * self.cfg.num_cols * self.cfg.size[1]
            mesh.apply_transform(transform)
            self.terrain_meshes.append(mesh)
            self._tiles[key] = origin + transform[:3, -1]
        self.terrain_origins[row, col] = self._tiles[key]
