#!/usr/bin/env bash
set -eu

# Set STUDENT_MODEL to a fine-tuned Flash .nemo to initialize the policy and reference.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_grpo.py LibriSpeech \
    --learning_rate 1e-6 \
    --loss_type cispo \
    --reward_metric wer \
    --num_generations 4 \
    --max_new_tokens 128 \
    --temperature 1.0 \
    --beta 0.04 \
    "$@"
