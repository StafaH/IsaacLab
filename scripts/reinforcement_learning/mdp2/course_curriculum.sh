#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run course_curriculum.sh RUN_ROOT prepare once, then RUN_ROOT {fixed|joint|task|goal|student|adaptive} SEED [test pair 0-3]
# Set RECOVERY_STEPS to delay course rewards. Set WALKER to a world-height checkpoint to initialize from walking.
# Set SMALL_STEPS=1 for the finer height progression and per-foot shaping, including during prepare.
# Use HOLD=6 to train balance during a longer final segment. Frozen evaluation always uses the full deadline.
# Use ASCENT=1 for taller obstacles, then ASCENT=2 to focus on the taller half with 10% tracking.
# ASCENT=3 adds more full-height training layouts and the last intermediate heights.
# Set LANDING to reward upright, low-speed descent toward the floor waypoint.
# ASCENT=4 isolates horizontal courses. ASCENT=5 adds back six towers and trains with the full deadline.
# ASCENT=6 mixes single-box approaches and landings with full routes.
# ASCENT=7 trains on both families. The student arm uses WALKER for lines and TOWER for ascents during training.
# ASCENT=8 adds diverse full routes and intermediate tower heights. Use adaptive to vary clip and task shares.
# ASCENT=9 pairs full towers with identical approaches capped at 57 and 61 cm and adds new lines.
# Set TRANSITION_WEIGHT to prioritize joining adjacent legs with poor transfer from standing starts.
# Use the same variables for frozen evaluation to select the corresponding checkpoint.
# RUN_ROOT contains the v15 teacher and v20/motions described in allocation_study.sh.
set -euo pipefail
root=$1 arm=$2
scripts=$(dirname "$0")
sets='lines@0+900:60-63,towers@0+900:70-73,lines@0.25+800:60-63,towers@0.25+800:70-73,lines@0.55+700:60-63,towers@0.55+700:70-73'
train=960,961,970,971,860,861,870,871,760,761,770,771,60,61,70,71,450,451
controls=963,973,863,873,763,773
version=v24
recipe=(--first_extra 0.25 --failed 0.5 --progress 10)
if [[ ${SMALL_STEPS:-0} == 1 && ${ASCENT:-0} == 0 ]]; then
    version=v25
    sets+=',lines@0.10+1000:60-63,towers@0.10+1000:70-73,lines@0.17+1100:60-63,towers@0.17+1100:70-73'
    train=960,970,1060,1070,1160,1170,860,870,760,770,60,70,1061,1071,1161,1171,861,871
    controls=1063,1073,1163,1173,863,873
    recipe=(--starts frontier --failed 0.75 --progress 5 --foot_clearance 12 --upright 3)
fi
# Continue from a small-step policy using the same seed geometries at progressively higher relief.
if [[ ${ASCENT:-0} == 1 || ${ASCENT:-0} == 2 ]]; then
    version=v27
    sets+=',lines@0.17+1100:60-63,towers@0.17+1100:70-73,lines@0.33+1200:60-63,towers@0.33+1200:70-73'
    sets+=',lines@0.42+1300:60-63,towers@0.42+1300:70-73,lines@0.68+1400:60-63,towers@0.68+1400:70-73'
    sets+=',lines@0.83+1500:60-63,towers@0.83+1500:70-73'
    train=1160,1170,860,870,1260,1270,1360,1370,760,770,1460,1470,1560,1570,60,70,1261,1271
    controls=863,873,1263,1273,763,773
    recipe=(--starts frontier --failed 0.75 --progress 5 --foot_clearance 12 --upright 3)
fi
share=0.25
if [[ ${ASCENT:-0} == 2 ]]; then
    version=v28
    train=1260,1270,1360,1370,760,770,1460,1470,1560,1570,60,70,1361,1371,761,771,1461,1471
    controls=1363,1373,763,773,1463,1473
    share=0.1
fi
if [[ ${ASCENT:-0} =~ ^[3456789]$ ]]; then
    version=v29
    sets+=',lines@0.68+1400:60-65,towers@0.68+1400:70-75,lines@0.83+1500:60-65,towers@0.83+1500:70-75'
    sets+=',lines@0.92+1600:60-65,towers@0.92+1600:70-75'
    train=760,770,1460,1470,1560,1570,1660,1670,60,70,61,71,64,74,65,75,1461,1471,1561,1571,1661,1671
    controls=1463,1473,1563,1573,1663,1673
    recipe=(--starts frontier --failed 0.75 --progress 5 --foot_clearance 12 --upright 3)
    share=0.1
fi
if [[ ${ASCENT:-0} == 4 ]]; then
    version=v32
    train=760,761,1460,1461,1464,1465,1560,1561,1564,1565,1660,1661,1664,1665,60,61,64,65,62,1462,1562,1662
    share=0.05
elif [[ ${ASCENT:-0} == 5 ]]; then
    version=v33
    train=760,761,1460,1461,1470,1471,1560,1561,1570,1571,1660,1661,70,74,60,61,64,65,62,1462,1562,1662
    recipe+=(--deadline total)
    share=0.05
fi
if [[ ${ASCENT:-0} =~ ^[6789]$ ]]; then
    version=v34
    sets+=',lines1:2001-2006,lines1:2009-2009,lines1:2016-2016,lines1:2018-2018,lines1:2020-2020'
    sets+=',lines1:2023-2024,lines1:2026-2026,lines1:2029-2029,lines1:2036-2036,lines1:2038-2038'
    train=2001,2002,2003,2004,2005,2006,2009,2016,2018,2020,2023,2024,1560,1561,1660,1661,60,61,64,65,70,74
    controls=2026,2029,2036,2038,1563,1663
    share=0.05
fi
if [[ ${ASCENT:-0} =~ ^[789]$ ]]; then
    version=v35
    train=2001,2002,2003,2004,2005,2006,1560,1570,1660,1670,60,70,61,71,64,74,65,75,1561,1571,1661,1671
    controls=1463,1473,1563,1573,1663,1673
    share=0.1
fi
if [[ ${ASCENT:-0} =~ ^[89]$ ]]; then
    version=v37
    sets+=",lines:3000-3011,towers:3020-3031,towers@0.90+100:3020-3027"
    train=2002,2003,2004,2005,2023,2024,60,61,64,65,70,71,74,75
    for route in {3000..3011} {3020..3031} {3120..3127}; do train+=",$route"; done
fi
if [[ ${ASCENT:-0} == 9 ]]; then
    version=v40
    sets+=",lines:3040-3051"
    for route in {3040..3051} {3220..3231} {3320..3331}; do train+=",$route"; done
fi
if [[ -n ${HOLD:-} ]]; then recipe+=(--segment 12 --hold "$HOLD"); fi
if [[ -n ${LANDING:-} ]]; then recipe+=(--landing "$LANDING"); fi
if [[ -n ${TRANSITION_WEIGHT:-} ]]; then recipe+=(--transition_weight "$TRANSITION_WEIGHT"); fi
out=${STUDY_DIR:-$root/$version}
export PARKOUR_MOTIONS=$out/motions PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
mkdir -p "$out"
if [[ $arm == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$root/v20/motions" "$PARKOUR_MOTIONS" 24 \
        "$sets"
    if [[ $version == v40 ]]; then
        for pair in "200 0.57" "300 0.61"; do
            read -r shift cap <<< "$pair"
            uv run --no-sync python "$scripts/make_long_courses.py" "$root/v20/motions" "$PARKOUR_MOTIONS" 24 \
                "towers@1+${shift}:3020-3031" "$cap"
        done
    fi
    exit
fi
seed=$3
height=terrain
prefix=$out/${arm}_s$seed
if [[ -n ${HOLD:-} ]]; then prefix=${prefix}_hold$HOLD; fi
if [[ -n ${LANDING:-} ]]; then prefix=${prefix}_land$LANDING; fi
if [[ -n ${TRANSITION_WEIGHT:-} ]]; then prefix=${prefix}_gap$TRANSITION_WEIGHT; fi
if [[ -n ${RECOVERY_STEPS:-} ]]; then prefix=${prefix}_r$RECOVERY_STEPS; fi
if [[ -n ${WALKER:-} ]]; then height=world; prefix=${prefix}_walk; fi
opts=(--share "$share")
case "$arm" in
    fixed) ;;
    student | adaptive)
        if [[ -z ${4:-} ]]; then
            opts+=(--distill "${WALKER:?}" --tower_expert "${TOWER:?}" --distill_half 0.5)
            if [[ $arm == adaptive ]]; then opts+=(--schedule deficit --allocation deficit --gate); fi
        fi
        ;;
    task) opts+=(--allocation deficit --gate) ;;
    joint) opts+=(--schedule deficit --allocation deficit --gate) ;;
    goal) opts=(--share 0) ;;
    *) exit 2 ;;
esac
# Six clip tasks and eight validation tasks in addition to the training courses.
IFS=, read -ra routes <<< "$train"
worlds=$((32 * (14 + ${#routes[@]})))
split=$controls,63,73
if [[ -n ${4:-} ]]; then
    [[ $4 =~ ^[0-3]$ ]] || exit 2
    split=$controls,46$4,47$4
    opts=(--share 0 --load "$prefix.pt" --frozen --first_episode --ladder 0,4 --segment 12 --deadline total
          --seed 91 --num_envs 64 --eval_envs "$((4 * worlds))" --iterations 400 --log_interval 400 --out "$prefix.test$4.json")
else
    if [[ -n ${RECOVERY_STEPS:-} ]]; then opts+=(--recovery_steps "$RECOVERY_STEPS"); fi
    if [[ -n ${WALKER:-} ]]; then opts+=(--load "$WALKER" --lr 0.0002 --max_lr 0.0005 --kl 0.04); fi
    opts+=(--seed "$seed" --num_envs 4096 --eval_envs "$worlds" --iterations "${UPDATES:-6000}" --log_interval 100
           --save "$prefix.pt" --out "$prefix.json")
fi
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height "$height" \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 0,5,22,23 --levels 0.8 --goals up,down --down_clips 0,5 --down_start top \
    --courses "$train,$split" --holdout_clips "$split" \
    --segment 5 --deadline segment --action_rate 0.1 --power 0.3 "${recipe[@]}" \
    --teacher "$root/v15/teacher_t_mix_lv_cx.pt" --teacher_world_height --teacher_log "$root/v15/t_mix_lv_cx_frozen.json" \
    --lr 0.001 --max_lr 0.002 --kl 0.12 --kl_final 0.03 "${opts[@]}"
