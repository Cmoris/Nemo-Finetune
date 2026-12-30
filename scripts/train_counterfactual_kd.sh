#!/usr/bin/env bash
set -eu

# Single process, FP32. Use a held-out REWARD_DATA manifest.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_counterfactual_kd.py LibriSpeech \
    --learning_rate 1e-5 \
    --policy_learning_rate 1e-3 \
    --temperature 1.5 \
    --reward_metric wer \
    --actions 0 0.25 0.5 0.75 1 \
    --entropy_coef 0.01 \
    "$@"
