# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isolate the G1 wrist collision surfaces for frozen climbing evaluations.

Pass a flattened USD from make_g1_rubber.py, a new USD path and the surfaces to retain on
both wrist yaw links. Set PARKOUR_ROBOT_USD to the resulting local asset for audit_courses.sh.
Compare first tall ledge clearance, irrespective of contact, against the unmodified asset.
The contact sensor reports aggregate link forces. Verify zero wrist loads in the no-contact
condition and include the walking policy alone as a control for global simulation changes.
The "none" variant can still press with the adjacent pitch link. Use "no_forearm" to
remove collisions on the elbow and all three wrist links on each arm.
"""

import argparse
from pathlib import Path

from pxr import Usd, UsdPhysics


def active_colliders(link):
    """Include the instanced collision meshes hidden by the ordinary prim traversal."""
    return {
        prim.GetPath()
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies())
        if prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    }


def isolate(stage, keep):
    """Change only the contact geometry. Keep the wrist links and their authored inertial properties."""
    if keep not in ("mesh", "pad", "none", "no_forearm"):
        raise ValueError("Specify mesh, pad, none or no_forearm")
    for side in ("left", "right"):
        link = stage.GetDefaultPrim().GetChild(f"{side}_wrist_yaw_link")
        mesh = link.GetChild("collisions")
        pad = link.GetChild("rubber_hand")
        if not (mesh and pad and link.HasAPI(UsdPhysics.MassAPI)):
            raise ValueError(f"Expected a rubber pad, collision mesh and mass on {link.GetPath()}")
        meshes = active_colliders(mesh)
        if not meshes or active_colliders(link) != meshes | {pad.GetPath()}:
            raise ValueError(f"Unexpected contact geometry on {link.GetPath()}")
        if keep != "mesh":
            mesh.SetActive(False)
        if keep != "pad":
            UsdPhysics.CollisionAPI(pad).CreateCollisionEnabledAttr().Set(False)
        expected = {"mesh": meshes, "pad": {pad.GetPath()}, "none": set(), "no_forearm": set()}
        if active_colliders(link) != expected[keep]:
            raise RuntimeError(f"Failed to isolate {keep} on {link.GetPath()}")
        if keep == "no_forearm":
            for joint in ("wrist_pitch", "wrist_roll", "elbow"):
                other = stage.GetDefaultPrim().GetChild(f"{side}_{joint}_link")
                if not active_colliders(other) or not other.HasAPI(UsdPhysics.MassAPI):
                    raise ValueError(f"Missing contact geometry or mass on {other.GetPath()}")
                other.GetChild("collisions").SetActive(False)
                if active_colliders(other):
                    raise RuntimeError(f"Unexpected contact geometry on {other.GetPath()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("keep", choices=["mesh", "pad", "none", "no_forearm"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    stage = Usd.Stage.Open(str(args.source))
    isolate(stage, args.keep)
    if not stage.GetRootLayer().Export(str(args.output)):
        raise RuntimeError(f"Could not write {args.output}")
