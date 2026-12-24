# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reproduce the from-scratch G1 allocation, finish timing and landing comparisons.

Use a fresh output directory ROOT outside the checkout. Supply the 30 Hz OmniRetarget
climb directory as ROOT/v20/motions (a symlink works). Set LAFAN_G1 to the directory
of Unitree G1 walking CSVs and PARKOUR_ROBOT_USD to the output of make_g1_rubber.py.

Run with uv run python run_parkour_study.py ROOT followed by one of these commands.

    list                  Print the job index, study, method and training seed.
    prepare               Create the training and development layouts once.
    train INDEX           Train on one visible GPU. Assign distinct indices to parallel workers.
    dev INDEX             Score the final weights on development layouts.
    reserve               Validate all development comparisons and freeze the checkpoint inventory
                          before creating independent evaluation layouts.
    test INDEX            Evaluate one frozen policy on the new layouts.
    score                 Print paired results on the reserved layouts.

Run train and dev for every index before reserve. Run test for every index before score.
All simulations use solid boxes. The target-distance intervention changes training only.
For the supplementary distance sweep, pass --clearance_curve to both test and score.

After the main comparison, use the same ROOT with --followup walking or --followup identity.
Use the flag on each command in the sequence list, train, reserve, test, score. Train only
indices 0, 1 and 2 from scratch. Test every listed index, including the original controls.
Each follow-up freezes its own checkpoint inventory before creating the additional layouts.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from score_identity import METHODS as IDENTITY_METHODS
from score_landings import CURVE_CM, STANDARD_CM

SCRIPTS = Path(__file__).resolve().parent
LANDINGS = ("deficit", "deficit_practice", "deficit_goal")
STUDIES = {
    "heights": ("height", "height_shuffled", "deficit_practice", "deficit", "deficit_goal"),
    "walklib": (
        "height",
        "height_shuffled",
        "deficit_practice",
        "deficit",
        "height_static",
        "uniform",
        "deficit_goal",
        "deficit_clips",
        "deficit_clips_shuffled",
    ),
    "finish": ("height", "height_static", "height_shuffled", "deficit_goal"),
    "braking": LANDINGS,
}


def seeds(group: str):
    """Use the original three training seeds for each library."""
    return range(221, 224) if group == "heights" else range(222, 225)


JOBS = [(group, method, seed) for group, methods in STUDIES.items() for seed in seeds(group) for method in methods]
FOLLOWUPS = {
    "walking": (
        "walklib",
        ("deficit_clips", "deficit_clips_balanced", "uniform", "deficit_clips_shuffled"),
        ("walk_test", "walk_mixed_test"),
    ),
    "identity": ("braking", IDENTITY_METHODS, ("identity", "identity_near")),
}


def jobs(followup: str | None):
    """Put the three missing policies first while retaining the original study indices."""
    if not followup:
        return JOBS
    group, methods, _ = FOLLOWUPS[followup]
    trials = [(group, method, seed) for method in methods for seed in seeds(group)]
    return sorted(trials, key=lambda trial: trial in JOBS)


def inventory(root: Path, followup: str | None):
    """Keep each reserved comparison tied to its own frozen checkpoints."""
    return root / (f"frozen_{followup}.json" if followup else "frozen.json")


def run(script: str, *args, log: Path | None = None, **settings):
    """Keep local experiment overrides out of the matched comparisons."""
    env = os.environ.copy()
    for key in (
        "FINISH_CLOCK",
        "VARY_LANDINGS",
        "MOTION_COST",
        "MOTION_ROOT",
        "STYLE_WEIGHT",
        "PROBE_DYNAMICS",
        "EXIT_ACTOR",
        "EXIT_DISTANCE",
        "EXIT_MATCH",
        "ROUTE_PREVIEW",
        "WALK_REFERENCES",
        "FINE_PHYSICS",
        "CONTACT_REGIONS",
        "DROP_DISTANCE",
        "DROP_PROBE",
        "COURSE_TRACE",
        "REPLICATION",
        "WORLDS",
        "UPDATES",
        "INTERVAL",
    ):
        env.pop(key, None)
    env.update(SOLID_BOXES="1", HEIGHT_STUDY="1", **settings)
    launcher = ["bash"] if script.endswith(".sh") else ["uv", "run", "--no-sync", "python"]
    command = [*launcher, SCRIPTS / script, *map(str, args)]
    if log is None:
        subprocess.run(command, env=env, check=True)
    else:
        with log.open("x") as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def prepare(root: Path, reserved: bool):
    """Share generated evaluation geometry across training conditions."""
    if not reserved:
        source = (root / "v20").resolve(strict=True)
        for group in STUDIES:
            path = root / group
            path.mkdir()
            (path / "v20").symlink_to(source, target_is_directory=True)
            run("unified_parkour.sh", path, "prepare", WALK_REFERENCES=str(int(group != "heights")))
    splits = ("3", "mixed_test", "mixed_near_test", "drops_test") if reserved else ("mixed", "mixed_near", "drops")
    for split in splits:
        run("audit_courses.sh", root, "prepare", REPLICATION=split)


def score(root: Path, reserved: bool, *, clearance_curve=False, followup=None):
    """Recheck allocation histories and paired course, timing and descent outcomes."""
    if followup:
        group, methods, _ = FOLLOWUPS[followup]
        folder = root / group / "scratch"
        if followup == "identity":
            run("score_identity.py", folder)
        else:
            args = ["--methods", *methods, "--seeds", *seeds(group), "--walk_holdout"]
            run("score_study.py", folder, *args)
            run("score_study.py", folder, *args, "--breakdown")
        return
    flags = ["--confirmation"] if reserved else []
    for group, methods in STUDIES.items():
        print(group, flush=True)
        run("score_study.py", root / group / "scratch", "--methods", *methods, "--seeds", *seeds(group), *flags)
    fixed, varied = root / "walklib/scratch", root / "braking/scratch"
    run(
        "score_study.py",
        fixed,
        "--finish_folder",
        root / "finish/scratch",
        "--methods",
        *STUDIES["finish"],
        "--seeds",
        *seeds("finish"),
        *flags,
    )
    probes = root / "confirmation/drop" if reserved else root / "braking"
    if reserved:
        flags.append("--reserved_drops")
    if clearance_curve:
        flags.append("--clearance_curve")
    run("score_landings.py", fixed, varied, probes, "--seeds", *seeds("braking"), "--near", *flags)


def reserve(root: Path, followup=None):
    """Only admit complete random-initialization runs and the last saved weights."""
    import torch
    from score_study import training_settings

    if followup:
        original = json.loads(inventory(root, None).read_text())
        reference = None
    else:
        score(root, False)
    frozen = {}
    for group, method, seed in jobs(followup):
        base = root / group / "scratch" / f"{method}_s{seed}"
        if followup:
            # Earlier controls predate both opt-in training interventions.
            settings, tasks = training_settings(base.with_suffix(".json"), seed)
            settings.setdefault("finish_clock", False)
            settings.setdefault("vary_landings", False)
            conditions = settings, tasks
            if reference is None:
                reference = conditions
            elif conditions != reference:
                raise ValueError(f"Unmatched follow-up training for {base}")
        config = json.loads(base.with_suffix(".json").read_text())["args"]
        expected = dict(
            num_envs=4096,
            steps=10,
            iterations=12000,
            solid_boxes=True,
            deadline="segment",
            eval_envs=1312 if group == "heights" else 1360,
        )
        if any(config[k] != v for k, v in expected.items()) or any(config.get(k) for k in ("climber", "finisher")):
            raise ValueError(f"Unexpected training condition for {base}")
        for key, study in (("vary_landings", "braking"), ("finish_clock", "finish")):
            if config.get(key, False) != (group == study):
                raise ValueError(f"Incorrect {key} for {base}")
        path = base.with_suffix(".pt")
        a, b = [torch.load(p, map_location="cpu", weights_only=True) for p in (path, Path(f"{base}_12000.pt"))]
        if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"Final checkpoint mismatch for {path}")
        key = str(path.relative_to(root))
        frozen[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        if followup and (group, method, seed) in JOBS and frozen[key] != original[key]:
            raise ValueError(f"Changed original control {path}")
    with inventory(root, followup).open("x") as stream:
        json.dump(frozen, stream, indent=2)
    if followup:
        for split in FOLLOWUPS[followup][2]:
            run("audit_courses.sh", root, "prepare", REPLICATION=split)
    else:
        prepare(root, True)


def evaluate(root: Path, group: str, method: str, seed: int, reserved: bool, *, clearance_curve=False, followup=None):
    """Record a nominal and a displaced trajectory per combined layout, plus all-start outcomes."""
    tag = f"{method}_s{seed}"
    base = root / group / "scratch" / tag
    checkpoint = base.with_suffix(".pt")
    if reserved:
        frozen = json.loads(inventory(root, followup).read_text())
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != frozen[str(checkpoint.relative_to(root))]:
            raise ValueError(f"Changed checkpoint {checkpoint}")
    paired = not followup and group in ("walklib", "braking") and method in LANDINGS
    if followup:
        routes = [(split, split) for split in FOLLOWUPS[followup][2]]
    else:
        routes = [("3", "test")] if reserved else [("scratch", "dev")]
        for family in ["mixed", "mixed_near"] if paired else ["mixed"]:
            split = family + ("_test" if reserved else "")
            routes.append((split, split))
    for split, suffix in routes:
        path = root / group if split == "scratch" else root
        trace = {"COURSE_TRACE": f"{base}.{suffix}.npz"} if "mixed" in split or split.startswith("identity") else {}
        run(
            "audit_courses.sh",
            path,
            checkpoint,
            f"{base}.{suffix}.json",
            log=Path(f"{base}.{suffix}.log"),
            REPLICATION=split,
            **trace,
        )
    if paired:
        probes = root / "confirmation/drop" if reserved else root / "braking"
        target = probes / ("fixed" if group == "walklib" else "varied")
        target.mkdir(exist_ok=True, parents=True)
        for cm in CURVE_CM if clearance_curve else STANDARD_CM:
            stem = target / f"{tag}.d{cm}"
            distance = {} if cm == 90 else {"DROP_DISTANCE": str(cm / 100)}
            run(
                "audit_courses.sh",
                root,
                checkpoint,
                f"{stem}.json",
                log=Path(f"{stem}.log"),
                REPLICATION="drops_test" if reserved else "drops",
                **distance,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("command", choices=("list", "prepare", "train", "dev", "reserve", "test", "score"))
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--clearance_curve", action="store_true")
    parser.add_argument("--followup", choices=FOLLOWUPS)
    args = parser.parse_args()
    if args.followup and (args.command in ("prepare", "dev") or args.clearance_curve):
        parser.error("Follow-ups reuse the original training layouts and have separate reserved evaluations")
    if args.clearance_curve and args.command not in ("test", "score"):
        parser.error("The supplementary distance sweep uses reserved layouts only")
    root = args.root.resolve()
    trials = jobs(args.followup)
    if args.command == "list":
        for i, job in enumerate(trials):
            print(i, *job)
    elif args.command == "prepare":
        prepare(root, False)
    elif args.command == "reserve":
        reserve(root, args.followup)
    elif args.command == "score":
        score(root, True, clearance_curve=args.clearance_curve, followup=args.followup)
    else:
        if args.index not in range(len(trials)):
            parser.error(f"Specify an index between 0 and {len(trials) - 1}")
        group, method, seed = trials[args.index]
        if args.command == "train":
            if args.followup and trials[args.index] in JOBS:
                parser.error("Reuse the original frozen control for this index")
            path = root / group
            run(
                "unified_parkour.sh",
                path,
                method,
                seed,
                log=path / "scratch" / f"{method}_s{seed}.log",
                WALK_REFERENCES=str(int(group != "heights")),
                VARY_LANDINGS=str(int(group == "braking")),
                FINISH_CLOCK=str(int(group == "finish")),
            )
        else:
            evaluate(
                root,
                group,
                method,
                seed,
                args.command == "test",
                clearance_curve=args.clearance_curve,
                followup=args.followup,
            )


if __name__ == "__main__":
    main()
