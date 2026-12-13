#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run one arm per GPU. Arguments are the run root, audit motion folder, initialization and tracking share.
set -euo pipefail
runner=$(dirname "$0")/approach.sh
scorer=$(dirname "$0")/score_approach.py
case $3 in
    approach) export INITIAL=$1/v15/c5_appr32_s0.pt ;;
    height) export INITIAL=$1/v15/c5_lv_cx_s0.pt ;;
    *) exit 2 ;;
esac
export TEACHER=$1/v15/teacher_t_c5_top_lvb.pt
mkdir -p "$1/v17"
for seed in 20 21 22; do
    prefix=$1/v17/${3}_track${4}_s$seed
    LEVEL=0.9,1.0,1.1,1.2 UPDATES=${UPDATES:-5000} TRAIN_ONLY=1 TRAIN_EVAL_ENVS=1408 \
        bash "$runner" "$1/v15" "$prefix" "$4" 0.5 "$seed" >"$prefix.log" 2>&1
    for scale in 1.1 1.0 1.2 0.9; do
        for shift in 0 0.65; do
            result=${prefix}_z${scale}_lead${shift}
            AUDIT=1 PARKOUR_MOTIONS=$2 LEVEL=$scale LEAD_IN=$shift REPORT=$result.json \
                bash "$runner" "$1/v15" "$prefix" evaluate 0 "$seed" >"$result.log" 2>&1
            uv run --no-sync python "$scorer" "$result.json"
        done
    done
done
