# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Make the G1 that climbs on hardware: 29 joints, no hands, a rubber hemisphere at the end of each wrist.

    make_g1_rubber.py <g1.usd of Isaac Sim> <out.usd> [radius] [mount]

The asset's ``left_hand`` and ``right_hand`` variants are set to ``None``, which leaves the 29-DoF body with 30
links, and the stage is flattened into one file. Each ``*_wrist_yaw_link`` gets a sphere of ``radius`` [m] (0.04 by
default) centred ``mount`` [m] along the link's x axis, by default 0.0415 where the palm mounts. Its front half is the
hemisphere, its back
half lies inside the wrist. The sphere collides and is drawn, and adds ``MASS`` kg to the link.
"""

import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics

MOUNT = Gf.Vec3d(0.0415, 0.003, 0.0)
MASS = 0.1

source, out = sys.argv[1], sys.argv[2]
radius = float(sys.argv[3]) if len(sys.argv) > 3 else 0.04
if len(sys.argv) > 4:
    MOUNT = Gf.Vec3d(float(sys.argv[4]), MOUNT[1], MOUNT[2])
stage = Usd.Stage.Open(source)
root = stage.GetDefaultPrim()
for name, value in {"Physics": "PhysX", "left_hand": "None", "right_hand": "None", "Sensor": "None"}.items():
    root.GetVariantSets().GetVariantSet(name).SetVariantSelection(value)
flat = Usd.Stage.Open(stage.Flatten())
root = flat.GetDefaultPrim()
for side in ("left", "right"):
    link = flat.GetPrimAtPath(root.GetPath().AppendChild(f"{side}_wrist_yaw_link"))
    # The palm's frame is all that is left of the hand.
    flat.RemovePrim(link.GetPath().AppendChild(f"{side}_hand_palm_link"))
    mount = MOUNT if side == "left" else Gf.Vec3d(MOUNT[0], -MOUNT[1], MOUNT[2])
    sphere = UsdGeom.Sphere.Define(flat, link.GetPath().AppendChild("rubber_hand"))
    sphere.CreateRadiusAttr(radius)
    sphere.AddTranslateOp().Set(mount)
    sphere.CreateDisplayColorAttr([Gf.Vec3f(0.02, 0.02, 0.02)])
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
    mass = UsdPhysics.MassAPI(link)
    mass.GetMassAttr().Set(mass.GetMassAttr().Get() + MASS)
flat.GetRootLayer().Export(out)
bodies = [p for p in flat.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
joints = [p for p in flat.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
print(f"{out}: {len(bodies)} bodies, {len(joints)} joints, hemispheres of {radius} m")
