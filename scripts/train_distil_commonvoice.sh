#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_distil.py CommonVoice \
    --learning_rate 1e-4 \
    --lambda 0 \
    --temperature 1.5 \
    "$@"
