#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_rad.py LibriSpeech \
    --learning_rate 1e-6 \
    --lora_enable True \
    --rad_variant rad \
    --rad_coefficient 0.1 \
    --initial_weight 0.0 \
    --num_generations 4 \
    "$@"
