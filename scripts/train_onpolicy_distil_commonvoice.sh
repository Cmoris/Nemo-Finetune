#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_onpolicy_distil.py CommonVoice \
    --learning_rate 1e-4 \
    --lambda 0.5 \
    --temperature 1.5 \
    --generation_temperature 1.0 \
    --max_new_tokens 128 \
    "$@"
