#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Every run starts from random weights, including any concurrently learned residual tracker.
# First run RUN_ROOT prepare, then RUN_ROOT METHOD SEED. Input data are raw motions in v20/motions.
set -euo pipefail
root=$1 method=$2
scripts=$(dirname "$0")
out=$root/scratch
export PARKOUR_MOTIONS=$out/motions PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
mkdir -p "$out"
full=$(seq -s, 6000 6007),$(seq -s, 6100 6107)
dev=$(seq -s, 6400 6403),$(seq -s, 6500 6503)
sets="lines:6000-6007,towers:6100-6107,lines:6400-6403,towers:6500-6503"
courses=$full,$dev
offsets=
for level in {0..7}; do
    factor=$(awk -v i="$level" 'BEGIN {print i/8}')
    offset=$((10000 + 200 * level))
    offsets+="$offset,"
    sets+=",lines@$factor+$offset:6000-6007,towers@$factor+$offset:6100-6107"
    courses+=",$(seq -s, $((6000 + offset)) $((6007 + offset))),$(seq -s, $((6100 + offset)) $((6107 + offset)))"
done
if [[ $method == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$root/v20/motions" "$PARKOUR_MOTIONS" 24 "$sets"
fi
clips=0,5,22,23
walk=
up=0,5,22,23
down=0,5
if [[ ${HEIGHT_STUDY:-0} == 1 ]]; then
    # The terrain grid has one common level. Give additional recordings their own tiles
    # without rescaling a pose or box. IDs encode 1000 times the source level plus clip ID.
    for spec in 924:24:0.9 1020:20:1.0 1024:24:1.0; do
        IFS=: read -r id original level <<< "$spec"
        for ext in csv json; do
            src="$PARKOUR_MOTIONS/climb_${original}_z$level.$ext"
            dst="$PARKOUR_MOTIONS/climb_${id}_z0.8.$ext"
            if [[ $method == prepare ]]; then ln -s "$(realpath -e "$src")" "$dst"; fi
            if [[ ! $dst -ef $src ]]; then
                echo "Prepare a separate run root with HEIGHT_STUDY=1 for $spec" >&2
                exit 2
            fi
        done
    done
    clips=0,5,15,22,23,24,924,1020,1024
    up=0,5,22,23,1020,1024
    down=0,5,15,24,924,1020
fi
# Six straight walks supplement six climbs and six descents on a fresh study root.
if [[ ${WALK_REFERENCES:-0} == 1 ]]; then
    if [[ ${HEIGHT_STUDY:-0} != 1 ]]; then
        echo "Walking references require HEIGHT_STUDY=1" >&2
        exit 2
    fi
    if [[ $method == prepare ]]; then
        uv run --no-sync python "$scripts/make_course_walks.py" "${LAFAN_G1:?}" "$PARKOUR_MOTIONS"
    fi
    walk=,1300,1301,1302,1303,1304,1305
    clips+=$walk
fi
if [[ $method == prepare ]]; then exit 0; fi
: "${PARKOUR_ROBOT_USD:?}"
seed=$3
prefix=$out/${method}_s$seed
share=0.25
case "$method" in
    uniform|transfer|progress|deficit|height) opts=(--allocation "$method") ;;
    paired_verified|paired_shuffled|paired_uniform|paired_deficit|paired_support_gap|paired_shuffled_gap)
        opts=(--allocation deficit --ladder 0,1,2,3,4 --practice_rule "${method#paired_}" --stop_practice --route_preview)
        ;;
    height_static) opts=(--allocation height --fixed_walk) ;;
    uniform_stop|transfer_stop|progress_stop|deficit_stop)
        opts=(--allocation "${method%_stop}" --quiet_finish) ;;
    uniform_walk|transfer_walk|progress_walk|deficit_walk)
        opts=(--allocation "${method%_walk}" --vary_walk_distance) ;;
    transfer_original|transfer_even|transfer_forward|transfer_forward_even)
        # Same six task slots, terrain origins, and ascent references in every cell.
        # Only the two descent references and the reset distribution for their trackers vary.
        # At z0.8 clips 15 and 24 point within 30 degrees of the descent at both ends
        # and have median standing foot clearance within 3 cm. See parkour_clips.py.
        clips=0,15,5,24,22,23
        opts=(--allocation transfer)
        if [[ $method == *forward* ]]; then down=15,24; fi
        if [[ $method == *_even ]]; then opts+=(--uniform_down_starts); fi
        ;;
    # Restore uniform goal probabilities after shuffling. Only tracking assignments change.
    deficit_clips_shuffled) opts=(--allocation deficit --allocation_role clips --shuffle_allocation) ;;
    deficit_clips_balanced) opts=(--allocation deficit --allocation_role clips --preserve_walk_share) ;;
    deficit_tracking_shuffled) opts=(--allocation deficit --shuffle_allocation --shuffle_tracking_only) ;;
    *_clips|*_practice) opts=(--allocation "${method%_*}" --allocation_role "${method##*_}") ;;
    *_shuffled) opts=(--allocation "${method%_*}" --shuffle_allocation) ;;
    *_goal) share=0; opts=(--allocation "${method%_*}") ;;
    *) exit 2 ;;
esac
if [[ ${SOLID_BOXES:-0} == 1 ]]; then opts+=(--solid_boxes); fi
if [[ ${ROUTE_PREVIEW:-0} == 1 && $method != paired_* ]]; then opts+=(--route_preview); fi
if [[ ${FINISH_CLOCK:-0} == 1 ]]; then opts+=(--finish_clock); fi
if [[ ${VARY_LANDINGS:-0} == 1 ]]; then opts+=(--vary_landings); fi
if [[ -n ${MOTION_COST:-} ]]; then opts+=(--motion_cost "$MOTION_COST"); fi
if [[ ${MOTION_ROOT:-0} == 1 ]]; then opts+=(--motion_root); fi
if [[ ${MOTION_LADDER:-0} == 1 ]]; then opts+=(--motion_ladder); fi
if [[ ${MOTION_ENVELOPE:-0} == 1 ]]; then opts+=(--motion_envelope); fi
if [[ ${HAND_SUPPORT:-0} == 1 ]]; then opts+=(--hands 1 --support_climbs); fi
if [[ ${SUPPORT_STARTS:-0} == 1 ]]; then opts+=(--support_starts); fi
if [[ -n ${LANDING_CLIPS:-} ]]; then opts+=(--landing_clips "$LANDING_CLIPS"); fi
if [[ ${REQUIRE_SUPPORT:-0} == 1 ]]; then opts+=(--require_support); fi
if [[ ${PRACTICE_SUPPORT:-0} == 1 ]]; then opts+=(--practice_support); fi
if [[ ${MATCH_APPROACH:-0} == 1 ]]; then opts+=(--match_approach); fi
if [[ ${LIFT_STARTS:-0} == 1 ]]; then opts+=(--lift_starts); fi
if [[ ${SUPPORTED_CLEARANCE:-0} == 1 ]]; then opts+=(--supported_clearance); fi
if [[ ${FOOT_TRANSFER:-0} == 1 ]]; then opts+=(--foot_transfer); fi
if [[ ${TOWARD_EDGE:-0} == 1 ]]; then opts+=(--toward_edge); fi
if [[ ${MOTION_FEEDBACK:-0} == 1 ]]; then opts+=(--motion_feedback); fi
if [[ -n ${JOINT_TRACKER:-} ]]; then opts+=(--joint_tracker "$JOINT_TRACKER"); fi
if [[ -n ${JOINT_LIMITS:-} ]]; then opts+=(--joint_limits "$JOINT_LIMITS"); fi
if [[ -n ${STYLE_WEIGHT:-} ]]; then opts+=(--style "$STYLE_WEIGHT"); fi
grace=10
if [[ -n ${PROBE_DYNAMICS:-} ]]; then
    opts+=(--probe_dynamics "$PROBE_DYNAMICS" --style_scene 0.25)
    prefix="${prefix}_dynamics_${PROBE_DYNAMICS}"
    if [[ -n ${EXIT_ACTOR:-} ]]; then
        exits=$(seq -s, 8200 8223)
        courses+=",$exits"
        dev+=",$exits"
        grace=0
        opts+=(--exit_actor "$EXIT_ACTOR" --exit_distance "${EXIT_DISTANCE:-0.9}")
        prefix+="_exit_${EXIT_DISTANCE:-0.9}"
        if [[ -n ${EXIT_MATCH:-} ]]; then
            opts+=(--exit_match "$EXIT_MATCH")
            prefix+="_$EXIT_MATCH"
        fi
    fi
fi
IFS=, read -ra routes <<< "$courses"
IFS=, read -ra references <<< "$up,$down$walk"
# Each task gets the same number of complete evaluation ladders.
eval_worlds=$(( (${#references[@]} + ${#routes[@]}) * 8 ))
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace "$grace" \
    --clips "$clips" --levels 0.8 --goals up,down --up_clips "$up" --down_clips "$down" --down_start top \
    --courses "$courses" --holdout_clips "$dev" --full_courses "$full" --course_offsets "${offsets}0" --share "$share" \
    --segment 12 --deadline segment --action_rate 0.1 --power 0.3 --starts frontier --transition_weight 3 \
    --failed 0.75 --progress 5 --foot_clearance 12 --upright 3 --hold 6 --landing 4 --recovery_steps 10 \
    --recovery_credit placement \
    --lr 0.001 --max_lr 0.002 --kl 0.12 --kl_final 0.03 --seed "$seed" --num_envs "${WORLDS:-4096}" \
    --eval_envs "$eval_worlds" --iterations "${UPDATES:-12000}" --interval "${INTERVAL:-100}" \
    --log_interval "${INTERVAL:-100}" --save "$prefix.pt" --snapshot_interval 2000 --out "$prefix.json" "${opts[@]}"
