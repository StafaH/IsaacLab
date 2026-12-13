#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run a matched continuation and first-episode evaluation on one visible GPU.
# Arguments are checkpoint directory, output prefix, tracking fraction, extra start probability and seed.
set -euo pipefail
: "${PARKOUR_MOTIONS:?Set the 30 Hz course directory}" "${PARKOUR_ROBOT_USD:?Set the G1 USD path}"
export PARKOUR_TILE=10 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
mkdir -p "$(dirname "$2")"
first=260 holdout=292 last=299
if [[ ${AUDIT:-0} == 1 ]]; then
    [[ $3 == baseline || $3 == evaluate ]] || exit 2
    first=300 holdout=300 last=339
fi
run=(uv run --no-sync python "$(dirname "$0")/train_parkour_course.py"
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --impact 0 --hard 1 --impact_limit 1500 --contact_grace 10
    --clips 5 --levels "${LEVEL:-1.0}" --holdout_clips "$(seq -s, "$holdout" "$last")" --courses "238,$(seq -s, "$first" "$last")"
    --goals up,down,updown --down_start top --segment 12 --deadline total --progress 2 --deadline_cost 30
    --teacher "${TEACHER:-$1/teacher_t_c5_top.pt}")
if [[ $3 == evaluate ]]; then
    policy=$2.pt
elif [[ $3 != baseline ]]; then
    "${run[@]}" --load "${INITIAL:-$1/c5_appr32_s0.pt}" --seed "$5" --share "$3" --first_extra "$4" --bank 0.3 \
        --num_envs 4096 --eval_envs "${TRAIN_EVAL_ENVS:-352}" --lr 0.0001 --max_lr 0.0003 --kl 0.03 --iterations "${UPDATES:-1000}" \
        --log_interval 100 --out "$2.json" --save "$2.pt"
    policy=$2.pt
    if [[ ${TRAIN_ONLY:-0} == 1 ]]; then exit 0; fi
else
    policy=$1/c5_appr32_s0.pt
fi
extra=()
if [[ -n ${CLIMBER:-} ]]; then extra+=(--climber "$CLIMBER"); fi
"${run[@]}" --load "$policy" --seed 91 --share 0 --num_envs 64 --eval_envs 2816 --ladder 0,4 \
    "${extra[@]}" --lead_in "${LEAD_IN:-0}" --first_episode --frozen --iterations 200 --log_interval 200 --out "${REPORT:-$2.eval.json}"
