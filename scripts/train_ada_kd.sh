#!/usr/bin/env bash
set -eu

# Calibrate --teacher_loss_threshold with compute_teacher_loss.py on the training split.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_ada_kd.py LibriSpeech \
    --learning_rate 1e-4 \
    --lambda 0.5 \
    --temperature 1.5 \
    --teacher_loss_threshold 1.0 \
    --k_start 8.0 \
    --k_end -8.0 \
    "$@"
