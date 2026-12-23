#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# First run RUN_ROOT prepare, then RUN_ROOT METHOD SEED. Default to a fresh student.
# Set PARKOUR_INIT to a shared full-actor checkpoint to compare adaptation from the same prior.
# The run root supplies the frozen clip tracker in v15 and motion files in v20/motions.
set -euo pipefail
root=$1 method=$2
scripts=$(dirname "$0")
out=$root/unified
export PARKOUR_MOTIONS=$out/motions PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
mkdir -p "$out"

# Independent seeds for full training, single boxes, practice and development. All difficulties
# are present from the first update. The clip tracker provides the only training labels.
full=$(seq -s, 6000 6007),$(seq -s, 6100 6107)
practice=$(seq -s, 6200 6215)
dev=$(seq -s, 6400 6403),$(seq -s, 6500 6503)
sets="lines:6000-6015,towers:6100-6115,lines1:6200-6215,lines:6400-6403,towers:6500-6503"
for i in {0..15}; do
    # Span flat ground through near-full relief in equal increments.
    factor=$(awk -v i="$i" 'BEGIN {print i/16}')
    for family in lines towers; do
        id=$((6300+i))
        if [[ $family == towers ]]; then id=$((id+16)); fi
        sets+=",$family@$factor+1000:$id-$id"
        practice+=",$((id+1000))"
    done
done
if [[ $method == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$root/v20/motions" "$PARKOUR_MOTIONS" 24 "$sets"
    exit
fi
: "${PARKOUR_ROBOT_USD:?}"
# Optional recovery ablation. Compare equal prefixes of the 12,000-update schedule with
# UPDATES=6000 KL_DECAY=1,1.5 bash unified_parkour.sh RUN_ROOT METHOD SEED placement (or waypoint).
optimizer=(--lr 0.001 --max_lr 0.002 --kl 0.12)
if [[ -n ${PARKOUR_INIT:-} ]]; then
    # Use the same settings as course_curriculum.sh when loading a walker.
    optimizer=(--load "$PARKOUR_INIT" --lr 0.0002 --max_lr 0.0005 --kl 0.04)
    out=$out/finetune
    mkdir -p "$out"
fi
seed=$3
credit=${4:-all}
prefix=$out/${method}_s$seed
if [[ $credit != all ]]; then prefix=$out/${credit}_${method}_s$seed; fi
# For an adaptive method, suffix _clips or _practice to adapt only that role, _goal to
# replace tracking with goal practice, or _replay to use task draws from another seed.
sampler=${method%_*}
share=0.07
case "$sampler" in
    uniform|transfer|progress) opts=(--allocation "$sampler") ;;
    deficit) opts=(--allocation deficit --gate --teacher_log "$root/v15/t_mix_lv_cx_frozen.json") ;;
    *) exit 2 ;;
esac
case "$method" in
    "$sampler") ;;
    *_clips|*_practice) opts+=(--allocation_role "${method##*_}") ;;
    *_goal) share=0 ;;
    *_replay)
        donor=$out/${sampler}_s${DONOR_SEED:?}.json
        if [[ $credit != all ]]; then donor=$out/${credit}_${sampler}_s${DONOR_SEED}.json; fi
        opts=(--replay_allocation "$donor")
        ;;
    *) exit 2 ;;
esac
courses=$(seq -s, 6000 6015),$(seq -s, 6100 6115),$practice,$dev
IFS=, read -ra routes <<< "$courses"
# Six clip tasks plus all courses. Each gets the same number of complete evaluation ladders.
eval_worlds=$(( (6 + ${#routes[@]}) * 16 ))
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 0,5,22,23 --levels 0.8 --goals up,down --down_clips 0,5 --down_start top \
    --courses "$courses" --holdout_clips "$dev" --full_courses "$full" --share "$share" \
    --segment 12 --deadline segment --action_rate 0.1 --power 0.3 --starts frontier --transition_weight 3 \
    --failed 0.75 --progress 5 --foot_clearance 12 --upright 3 --hold 6 --landing 4 --recovery_steps 10 \
    --recovery_credit "$credit" --kl_decay "${KL_DECAY:-0.5,0.75}" \
    --teacher "$root/v15/teacher_t_mix_lv_cx.pt" --teacher_world_height \
    "${optimizer[@]}" --kl_final 0.03 --seed "$seed" --num_envs "${WORLDS:-4096}" \
    --eval_envs "$eval_worlds" --iterations "${UPDATES:-12000}" --interval "${INTERVAL:-100}" \
    --log_interval "${INTERVAL:-100}" --save "$prefix.pt" --snapshot_interval 2000 --out "$prefix.json" "${opts[@]}"
