#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run course_curriculum.sh RUN_ROOT prepare once, then RUN_ROOT {fixed|joint|goal} SEED [test pair 0-3]
# Set RECOVERY_STEPS to delay course rewards. Set WALKER to a world-height checkpoint to initialize from walking.
# Use the same variables for frozen evaluation to select the corresponding checkpoint.
# RUN_ROOT contains the v15 teacher and v20/motions described in allocation_study.sh.
set -euo pipefail
root=$1 arm=$2
scripts=$(dirname "$0")
out=${STUDY_DIR:-$root/v24}
export PARKOUR_MOTIONS=$out/motions PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
mkdir -p "$out"
if [[ $arm == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$root/v20/motions" "$PARKOUR_MOTIONS" 24 \
        'lines@0+900:60-63,towers@0+900:70-73,lines@0.25+800:60-63,towers@0.25+800:70-73,lines@0.55+700:60-63,towers@0.55+700:70-73'
    exit
fi
seed=$3
height=terrain
prefix=$out/${arm}_s$seed
if [[ -n ${RECOVERY_STEPS:-} ]]; then prefix=${prefix}_r$RECOVERY_STEPS; fi
if [[ -n ${WALKER:-} ]]; then height=world; prefix=${prefix}_walk; fi
opts=(--share 0.25)
case "$arm" in
    fixed) ;;
    joint) opts+=(--schedule deficit --allocation deficit --gate) ;;
    goal) opts=(--share 0) ;;
    *) exit 2 ;;
esac
split=963,973,863,873,763,773,63,73
if [[ -n ${4:-} ]]; then
    [[ $4 =~ ^[0-3]$ ]] || exit 2
    split=963,973,863,873,763,773,46$4,47$4
    opts=(--share 0 --load "$prefix.pt" --frozen --first_episode --ladder 0,4 --segment 12 --deadline total
          --seed 91 --num_envs 64 --eval_envs 4096 --iterations 400 --log_interval 400 --out "$prefix.test$4.json")
else
    if [[ -n ${RECOVERY_STEPS:-} ]]; then opts+=(--recovery_steps "$RECOVERY_STEPS"); fi
    if [[ -n ${WALKER:-} ]]; then opts+=(--load "$WALKER" --lr 0.0002 --max_lr 0.0005 --kl 0.04); fi
    opts+=(--seed "$seed" --num_envs 4096 --eval_envs 1024 --iterations "${UPDATES:-6000}" --log_interval 100
           --save "$prefix.pt" --out "$prefix.json")
fi
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height "$height" \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 0,5,22,23 --levels 0.8 --goals up,down --down_clips 0,5 --down_start top \
    --courses "960,961,970,971,860,861,870,871,760,761,770,771,60,61,70,71,450,451,$split" --holdout_clips "$split" \
    --segment 5 --deadline segment --first_extra 0.25 --action_rate 0.1 --power 0.3 --failed 0.5 --progress 10 \
    --teacher "$root/v15/teacher_t_mix_lv_cx.pt" --teacher_world_height --teacher_log "$root/v15/t_mix_lv_cx_frozen.json" \
    --lr 0.001 --max_lr 0.002 --kl 0.12 --kl_final 0.03 "${opts[@]}"
