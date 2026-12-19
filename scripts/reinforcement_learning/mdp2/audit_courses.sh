#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run audit_courses.sh RUN_ROOT prepare once. Then pass RUN_ROOT CHECKPOINT OUTPUT_JSON.
# Requires PARKOUR_ROBOT_USD and the same world-height full actor as the course curriculum.
set -euo pipefail
scripts=$(dirname "$0")
export PARKOUR_MOTIONS="$1/v36/motions" PARKOUR_TILE=24 PARKOUR_SIM_DT=0.0083333333 PARKOUR_DECIMATION=4
if [[ $2 == prepare ]]; then
    uv run --no-sync python "$scripts/make_long_courses.py" "$1/v20/motions" "$PARKOUR_MOTIONS" 24 \
        'lines:560-567,towers:570-577'
    exit
fi
: "${PARKOUR_ROBOT_USD:?}"
courses=560,561,562,563,564,565,566,567,570,571,572,573,574,575,576,577
uv run --no-sync python "$scripts/train_parkour_course.py" \
    --gains stiff --residual_rad 0.5 --ema 0.5 --damping 0.1 --hidden 512 256 128 --actor full --root_height world \
    --unsafe 1 --unsafe_limit 300 --unsafe_after 0 --hard 1 --impact_limit 1500 --contact_grace 10 \
    --clips 5 --levels 0.8 --goals up --courses "$courses" --holdout_clips "$courses" --segment 12 --deadline total \
    --load "$2" --seed 103 --share 0 --num_envs 64 --eval_envs 1088 --ladder 0,4 --first_episode --frozen \
    --iterations 400 --log_interval 400 --out "$3"
uv run --no-sync python "$scripts/score_courses.py" --audit "$3"
