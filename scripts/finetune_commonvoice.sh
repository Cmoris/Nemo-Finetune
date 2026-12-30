#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" finetune.py CommonVoice \
    --learning_rate 1e-4 \
    --lora_enable False \
    --warmup_steps 50 \
    "$@"
