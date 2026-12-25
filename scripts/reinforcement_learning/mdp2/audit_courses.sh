#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run audit_courses.sh RUN_ROOT prepare once. Then pass RUN_ROOT CHECKPOINT OUTPUT_JSON.
# Requires PARKOUR_ROBOT_USD and the same world-height full actor as the course curriculum.
set -euo pipefail
scripts=$(dirname "$0")
# Set REPLICATION=1 during preparation and scoring for 24 independent layouts per family.
cap=() audit=() scoring=()
iterations=400 ladder=0,4 deadline=total
version=v36 seed=103 worlds=1088 split=--audit
sets=lines:560-567,towers:570-577
courses=560,561,562,563,564,565,566,567,570,571,572,573,574,575,576,577
if [[ ${REPLICATION:-0} == 1 ]]; then
    version=v38 seed=104 worlds=3136 split=--replication
    # Diagnostic only. Keep the capped courses separate from the original replication.
    if [[ ${HEIGHT_DIAGNOSTIC:-0} == 1 ]]; then version=v39; cap=(0.54); fi
    sets=lines:4000-4023,towers:4100-4123
    courses=$(seq -s, 4000 4023),$(seq -s, 4100 4123)
fi
# REPLICATION=2 reserves a fresh split after training decisions on the first replication.
if [[ ${REPLICATION:-0} == 2 ]]; then
    version=v41 seed=105 worlds=3136 split=--confirmation
    sets=lines:5000-5023,towers:5100-5123
    courses=$(seq -s, 5000 5023),$(seq -s, 5100 5123)
fi
# Untouched confirmation courses and a separate development split for the one-stage student.
if [[ ${REPLICATION:-0} == 3 ]]; then
    version=unified_test seed=207 worlds=3136 split=--unified
    sets=lines:8000-8023,towers:8100-8123
    courses=$(seq -s, 8000 8023),$(seq -s, 8100 8123)
elif [[ ${REPLICATION:-0} == paired_routes ]]; then
    # New layouts for paired practice. The last two families have identical geometry.
    version=paired_routes seed=216 worlds=6208 split=--paired_routes iterations=480
    sets=lines:30000-30023,towers:30100-30123,mixed:30200-30223,mixed_near@0.52+100:30200-30223
    courses=$(seq -s, 30000 30023),$(seq -s, 30100 30123),$(seq -s, 30200 30223),$(seq -s, 30300 30323)
elif [[ ${REPLICATION:-0} == ledge_test ]]; then
    # Fresh lines, towers and mixed courses for the tall ledge study. Use 32 copies of each start per layout.
    version=ledge_test seed=218 worlds=4672 split=--ledge_test iterations=480
    sets=lines:32000-32023,towers:32100-32123,mixed:32200-32223
    courses=$(seq -s, 32000 32023),$(seq -s, 32100 32123),$(seq -s, 32200 32223)
    # Reproduce the frozen relay when a climber is supplied. Explicit overrides are for ablations.
    if [[ -n ${LEDGE_ACTOR:-} ]]; then
        : "${LEDGE_COMMAND:=turn}" "${LEDGE_BRAKE:=1}" "${LEDGE_STAND:=1}"
    fi
elif [[ ${REPLICATION:-0} == walk_test ]]; then
    # Independent layouts for the walking allocation intervention.
    version=walk_test seed=213 worlds=3136 split=--walk_test
    sets=lines:9200-9223,towers:9300-9323
    courses=$(seq -s, 9200 9223),$(seq -s, 9300 9323)
elif [[ ${REPLICATION:-0} == walk_mixed_test ]]; then
    version=walk_mixed_test seed=214 worlds=1600 split=--walk_mixed_test iterations=480
    sets=mixed:9400-9423
    courses=$(seq -s, 9400 9423)
elif [[ ${REPLICATION:-0} == identity || ${REPLICATION:-0} == identity_near ]]; then
    # Paired combined routes for testing clip identity with adaptive goal sampling.
    version=identity seed=215 worlds=1600 split=--identity iterations=480
    sets=mixed:9600-9623
    courses=$(seq -s, 9600 9623)
    if [[ $REPLICATION == identity_near ]]; then
        version=identity_near split=--identity_near
        sets=mixed_near@0.52+100:9600-9623
        courses=$(seq -s, 9700 9723)
    fi
elif [[ ${REPLICATION:-0} == mixed || ${REPLICATION:-0} == mixed_near ]]; then
    # Six line legs plus four climbs and up to three turns need 4,680 control steps at 30 Hz.
    version=unified_mixed seed=208 worlds=1600 split=--mixed iterations=480
    sets=mixed:8200-8223
    courses=$(seq -s, 8200 8223)
    if [[ $REPLICATION == mixed_near ]]; then
        version=mixed_near split=--mixed_near
        sets=mixed_near@0.52+100:8200-8223
        courses=$(seq -s, 8300 8323)
    fi
elif [[ ${REPLICATION:-0} == mixed_test || ${REPLICATION:-0} == mixed_near_test ]]; then
    version=mixed_test seed=211 worlds=1600 split=--mixed_test iterations=480
    sets=mixed:8700-8723
    courses=$(seq -s, 8700 8723)
    if [[ $REPLICATION == mixed_near_test ]]; then
        version=mixed_near_test split=--mixed_near_test
        sets=mixed_near@0.52+100:8700-8723
        courses=$(seq -s, 8800 8823)
    fi
elif [[ ${REPLICATION:-0} == drops || ${REPLICATION:-0} == drops_test ]]; then
    # The same approach, box footprint and landing at two heights. Start on the floor or on top.
    version=paired_drops seed=209 worlds=3136 split=--drops iterations=80 ladder=0,1
    audit=(--drop_audit)
    if [[ -n ${DROP_DISTANCE:-} ]]; then audit+=(--drop_distance "$DROP_DISTANCE"); fi
    # Auxiliary diagnostics. Renew the 12 s clock on arrival, optionally clearing the two
    # sources of action memory for the first command on top. Preserve the original drop test.
    if [[ -n ${DROP_PROBE:-} ]]; then
        deadline=segment
        audit+=(--drop_probe "$DROP_PROBE")
    fi
    sets=drop@0.45+100:8400-8423,drop@0.58+200:8400-8423
    courses=$(seq -s, 8500 8523),$(seq -s, 8600 8623)
    if [[ $REPLICATION == drops_test ]]; then
        if [[ -n ${DROP_PROBE:-} ]]; then
            echo "The reserved drops use the original total deadline" >&2
            exit 2
        fi
        version=paired_drops_test seed=212 split=--drops_test
        sets=drop@0.45+100:8900-8923,drop@0.58+200:8900-8923
        courses=$(seq -s, 9000 9023),$(seq -s, 9100 9123)
    fi
elif [[ ${REPLICATION:-0} == dev || ${REPLICATION:-0} == scratch ]]; then
    version=unified seed=206 worlds=576 split=--dev
    if [[ $REPLICATION == scratch ]]; then version=scratch; fi
    courses=$(seq -s, 6400 6403),$(seq -s, 6500 6503)
    if [[ $2 == prepare ]]; then exec bash "$scripts/unified_parkour.sh" "$1" prepare; fi
fi
export PARKOUR_MOTIONS="$1/$version/motions" PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
# Supplementary development check. Keep one action every 1/30 s and the original geometry.
if [[ ${FINE_PHYSICS:-0} == 1 ]]; then
    if [[ ${REPLICATION:-0} != mixed && ${REPLICATION:-0} != drops ]]; then
        echo "Use the finer timestep only for development combined or single-drop evaluations" >&2
        exit 2
    fi
    export PARKOUR_SIM_DT=0.004166666667 PARKOUR_DECIMATION=8
    scoring+=(--fine_physics)
fi
if [[ $2 == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$1/v20/motions" "$PARKOUR_MOTIONS" 24 \
        "$sets" "${cap[@]}"
    exit
fi
: "${PARKOUR_ROBOT_USD:?}"
if [[ -n ${COURSE_TRACE:-} ]]; then audit+=(--course_trace "$COURSE_TRACE"); fi
if [[ -n ${TRACE_REPLICAS:-} ]]; then audit+=(--trace_replicas "$TRACE_REPLICAS"); fi
if [[ ${SUPPORT_AUDIT:-0} == 1 ]]; then audit+=(--support_audit); fi
if [[ ${CONTACT_REGIONS:-0} == 1 ]]; then audit+=(--contact_regions); fi
if [[ ${SOLID_BOXES:-0} == 1 ]]; then audit+=(--solid_boxes); fi
if [[ ${ROUTE_PREVIEW:-0} == 1 ]]; then audit+=(--route_preview); fi
if [[ -n ${LEDGE_ACTOR:-} ]]; then
    audit+=(--ledge_actor "$LEDGE_ACTOR" --ledge_command "${LEDGE_COMMAND:-course}")
    if [[ ${LEDGE_BRAKE:-0} == 1 ]]; then audit+=(--ledge_brake); fi
    if [[ ${LEDGE_ARRIVAL:-0} == 1 ]]; then audit+=(--ledge_arrival); fi
    if [[ ${LEDGE_STAND:-0} == 1 ]]; then audit+=(--ledge_stand); fi
    if [[ ${LEDGE_MASK:-0} == 1 ]]; then audit+=(--ledge_mask); fi
fi
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 5 --levels 0.8 --goals up --courses "$courses" --holdout_clips "$courses" --segment 12 --deadline "$deadline" \
    --load "$2" --seed "$seed" --share 0 --num_envs 64 --eval_envs "$worlds" --ladder "$ladder" --first_episode --frozen \
    --iterations "$iterations" --log_interval "$iterations" --out "$3" "${audit[@]}"
uv run --no-sync python "$scripts/score_courses.py" "$split" "${scoring[@]}" "$3"
