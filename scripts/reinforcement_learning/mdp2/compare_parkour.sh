#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Compare samplers on separate devices. Usage: compare_parkour.sh RUN_ROOT [SEED...]
# Use identical budgets, raw motions, and random initialization. MIXED=1 also scores continuous
# courses after training. Prepare their geometry once with REPLICATION=mixed audit_courses.sh RUN_ROOT prepare.
set -euo pipefail
root=$1
shift
if [[ $# == 0 ]]; then set -- 180; fi
scripts=$(dirname "$0")
out=$root/scratch
if [[ ${HEIGHT_STUDY:-0} == 1 && ( -n ${CONTROL_SAMPLER:-} || ${WALK_STUDY:-0} == 1 || ${DESCENT_STUDY:-0} == 1 ) ]]; then
    echo "Use HEIGHT_STUDY separately from other comparisons" >&2
    exit 2
fi
methods=(uniform deficit progress transfer)
# Same practice rule in all cells. Only the tracking sampler differs.
if [[ ${HEIGHT_STUDY:-0} == 1 ]]; then
    methods=(deficit_practice deficit height height_shuffled)
fi
# Follow the walking study with a fixed flat-step preference, goal rewards alone
# and uniform selection for both roles. Reuse the same geometry and training seeds.
if [[ ${HEIGHT_CONTROLS:-0} == 1 ]]; then
    if [[ ${HEIGHT_STUDY:-0} != 1 || ${WALK_REFERENCES:-0} != 1 ]]; then
        echo "HEIGHT_CONTROLS requires HEIGHT_STUDY=1 and WALK_REFERENCES=1" >&2
        exit 2
    fi
    methods=(height_static deficit_goal uniform)
fi
if [[ ${WALK_STUDY:-0} == 1 ]]; then
    if [[ -n ${CONTROL_SAMPLER:-} || ${DESCENT_STUDY:-0} == 1 ]]; then
        echo "Use WALK_STUDY separately from CONTROL_SAMPLER or DESCENT_STUDY" >&2
        exit 2
    fi
    methods=(uniform_walk deficit_walk progress_walk transfer_walk)
fi
# Set CONTROL_SAMPLER to the rule studied. The goal condition reallocates the entire
# tracking budget to goal practice. All four controls still start from random weights.
if [[ -n ${CONTROL_SAMPLER:-} ]]; then
    if [[ ${DESCENT_STUDY:-0} == 1 || ! $CONTROL_SAMPLER =~ ^(progress|transfer)$ ]]; then
        echo "Use CONTROL_SAMPLER=progress or transfer separately from DESCENT_STUDY" >&2
        exit 2
    fi
    methods=("${CONTROL_SAMPLER}_clips" "${CONTROL_SAMPLER}_practice" "${CONTROL_SAMPLER}_shuffled" "${CONTROL_SAMPLER}_goal")
fi
if [[ ! -d $out/motions ]]; then bash "$scripts/unified_parkour.sh" "$root" prepare; fi
# DESCENT_STUDY=1 crosses the choice of downward references with the sampling of tracking starts.
if [[ ${DESCENT_STUDY:-0} == 1 ]]; then
    methods=(transfer_original transfer_even transfer_forward transfer_forward_even)
    if [[ ! -d $root/paired_drops/motions ]]; then REPLICATION=drops bash "$scripts/audit_courses.sh" "$root" prepare; fi
fi
for seed in "$@"; do
    for method in "${methods[@]}"; do
        if [[ -e ${out}/${method}_s${seed}.log ]]; then
            echo "Run already exists for $method seed $seed" >&2
            exit 1
        fi
    done
done

run_method() {
    local method=$1 seed prefix
    export CUDA_VISIBLE_DEVICES=$2
    shift 2
    for seed in "$@"; do
        prefix=$out/${method}_s$seed
        bash "$scripts/unified_parkour.sh" "$root" "$method" "$seed" >"$prefix.log" 2>&1
        if [[ ${DESCENT_STUDY:-0} == 1 ]]; then
            REPLICATION=drops bash "$scripts/audit_courses.sh" "$root" "$prefix.pt" "$prefix.drops.json" >"$prefix.drops.log" 2>&1
        fi
        REPLICATION=scratch bash "$scripts/audit_courses.sh" "$root" "$prefix.pt" "$prefix.dev.json" >"$prefix.dev.log" 2>&1
        if [[ ${MIXED:-0} == 1 ]]; then
            REPLICATION=mixed bash "$scripts/audit_courses.sh" "$root" "$prefix.pt" "$prefix.mixed.json" >"$prefix.mixed.log" 2>&1
        fi
    done
}

jobs=()
for gpu in "${!methods[@]}"; do
    run_method "${methods[$gpu]}" "$gpu" "$@" &
    jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do wait "$job" || status=1; done
if ((status)); then exit 1; fi
for seed in "$@"; do
    prefixes=()
    for method in "${methods[@]}"; do prefixes+=("$out/${method}_s$seed"); done
    uv run --no-sync python "$scripts/score_courses.py" --dev "${prefixes[@]/%/.dev.json}"
    if [[ ${DESCENT_STUDY:-0} == 1 ]]; then
        uv run --no-sync python "$scripts/score_courses.py" --descent_study "${prefixes[@]/%/.drops.json}"
    fi
    if [[ ${MIXED:-0} == 1 ]]; then
        uv run --no-sync python "$scripts/score_courses.py" --mixed "${prefixes[@]/%/.mixed.json}"
    fi
done
