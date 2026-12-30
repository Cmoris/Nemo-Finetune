#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train.py manifest \
    --learning_rate 3e-4 \
    --lora_enable False \
    --warmup_steps 50 \
    "$@"
