#!/usr/bin/env bash
set -eu

exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_encoder_distil.py LibriSpeech \
    --learning_rate 1e-5 \
    --lambda 0.5 \
    --temperature 1.5 \
    "$@"
