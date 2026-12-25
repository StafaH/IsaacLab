#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Train the reference-free actor and its residual tracker from random weights.
# The input is the original G1 clip library with the six training walks from make_course_walks.py.
# Usage: ledge_transfer.sh MOTIONS RUN_FOLDER source|arrivals|shallow|depth SEED
set -euo pipefail
scripts=$(dirname "$0")
source_dir=$(realpath "$1")
out=$(realpath -m "$2")
mode=$3
seed=$4
: "${PARKOUR_ROBOT_USD:?}"
mkdir -p "$out"
if [[ -e $out/actor.json || -e $out/actor.pt ]]; then
    echo "Choose a new run folder for this seed" >&2
    exit 1
fi
export PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4 OPENBLAS_NUM_THREADS=1
clips=22,23
case "$mode" in
    source)
        export PARKOUR_MOTIONS=$source_dir
        variant=(--levels 0.8 --eval_envs 320 --ladder 0,1,2,3,4 --trace "$out/actor.npz" --video_steps 350)
        ;;
    arrivals)
        export PARKOUR_MOTIONS=$out/motions
        uv run --no-sync python "$scripts/make_ledge_practice.py" "$source_dir" "$PARKOUR_MOTIONS"
        variant=(--levels 0.7,0.8,0.9,1.0 --courses 2200,2201,2202,2203 --solid_boxes --segment 10
            --eval_envs 480 --ladder 0,4)
        ;;
    shallow|depth)
        export PARKOUR_MOTIONS=$out/motions
        uv run --no-sync python "$scripts/make_ledge_practice.py" "$source_dir" "$PARKOUR_MOTIONS" --variant "$mode"
        clips+=,2222,2223
        variant=(--levels 0.7,0.8,0.9,1.0 --solid_boxes --eval_envs 480 --ladder 0,4)
        ;;
    *) echo "Use source, arrivals, shallow or depth" >&2; exit 1 ;;
esac
uv run --no-sync python "$scripts/train_parkour_course.py" --clips "$clips" --goals up --actor full \
    --root_height world --share 0.6666666666666666 --schedule fixed --allocation uniform --seed "$seed" \
    --gains stiff --residual_rad 0.5 --damping 0.1 --ema 0.5 --unsafe 1 --unsafe_limit 300 --impact_limit 1500 \
    --contact_grace 10 --hard 1 --hands 5 --ee_lost 0.25 --joint_tracker learned --hidden 1024 512 256 \
    --kl_final 0.03 --num_envs 3072 --iterations 6000 --log_interval 100 --snapshot_interval 2000 \
    --out "$out/actor.json" --save "$out/actor.pt" "${variant[@]}"
sha256sum "$out/actor.pt" > "$out/actor.frozen"
if [[ $mode == source ]]; then
    uv run --no-sync python "$scripts/score_hand_support.py" --source_clips "$PARKOUR_MOTIONS" \
        "$PARKOUR_ROBOT_USD" "$out/actor.npz" > "$out/actor.support.json"
fi
sha256sum -c "$out/actor.frozen"
