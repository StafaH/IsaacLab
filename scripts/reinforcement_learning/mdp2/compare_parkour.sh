#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Compare all four samplers on separate devices. Usage: compare_parkour.sh RUN_ROOT [SEED...]
# Uses the same frozen clip teacher and training budget. Score only development layouts here.
set -euo pipefail
root=$1
shift
if [[ $# == 0 ]]; then set -- 180; fi
scripts=$(dirname "$0")
out=$root/unified
if [[ ! -d $out/motions ]]; then bash "$scripts/unified_parkour.sh" "$root" prepare; fi
for seed in "$@"; do
    for method in uniform deficit progress transfer; do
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
        REPLICATION=dev bash "$scripts/audit_courses.sh" "$root" "$prefix.pt" "$prefix.dev.json" >"$prefix.dev.log" 2>&1
    done
}

methods=(uniform deficit progress transfer)
jobs=()
for gpu in "${!methods[@]}"; do
    run_method "${methods[$gpu]}" "$gpu" "$@" &
    jobs+=("$!")
done
status=0
for job in "${jobs[@]}"; do wait "$job" || status=1; done
if ((status)); then exit 1; fi
for seed in "$@"; do
    uv run --no-sync python "$scripts/score_courses.py" --dev "$out/"{uniform,deficit,progress,transfer}"_s$seed.dev.json"
done
