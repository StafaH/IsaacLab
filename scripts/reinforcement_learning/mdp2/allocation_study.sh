#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# One matched continuation or frozen transfer evaluation. Arguments are run root, arm, seed and optional test pair.
# Generate PARKOUR_MOTIONS with make_long_courses.py and sets
# lines1near:450-451,lines2:452-453,lines:460-463,towers:470-473 on 24 m tiles.
set -euo pipefail
: "${PARKOUR_MOTIONS:?}" "${PARKOUR_ROBOT_USD:?}"
export PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
root=$1 arm=$2 seed=$3
out=${STUDY_DIR:-$root/v20}
mkdir -p "$out"
prefix=$out/${arm}_s$seed
updates=${UPDATES:-5000}
interval=${INTERVAL:-100}
split=63,73
opts=(--share 0.5)
case "$arm" in
    fixed) ;;
    goal) opts=(--share 0) ;;
    sequential) opts=(--share 0 --schedule two_stage --switch "$((updates / 2))") ;;
    objective) opts+=(--schedule deficit --gate) ;;
    task) opts+=(--allocation deficit --gate) ;;
    joint) opts+=(--schedule deficit --allocation deficit --gate) ;;
    state) opts+=(--schedule deficit --allocation deficit --gate --starts frontier) ;;
    replay) if [[ -z ${4:-} ]]; then opts+=(--replay_allocation "$out/joint_s${DONOR_SEED:?}.json"); fi ;;
    *) exit 2 ;;
esac
if [[ -n ${4:-} ]]; then
    [[ $4 =~ ^[0-3]$ ]] || exit 2
    split="46$4,47$4"
    opts=(--share 0 --frozen --first_episode --ladder 0,4 --load "$prefix.pt" --seed 91
          --iterations 400 --log_interval 400 --num_envs 64 --eval_envs 1152 --out "$prefix.test$4.json")
else
    opts+=(--seed "$seed" --iterations "$updates" --log_interval "$interval" --interval "$interval"
           --load "$root/v17/height_track0.5_s20.pt" --num_envs "${WORLDS:-4096}" --eval_envs 576
           --lr 0.0001 --max_lr 0.0003 --kl 0.03 --out "$prefix.json" --save "$prefix.pt")
fi
uv run --no-sync python "$(dirname "$0")/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --impact 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 0,5,22,23 --levels 0.8 --goals up,down --down_clips 0,5 --down_start top \
    --courses "60,61,62,70,71,72,450,451,452,453,$split" --holdout_clips "$split" --segment 12 --deadline total \
    --teacher "$root/v15/teacher_t_mix_lv_cx.pt" --teacher_log "$root/v15/t_mix_lv_cx_frozen.json" \
    --progress 2 --deadline_cost 30 "${opts[@]}"
