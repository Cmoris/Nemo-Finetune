#!/usr/bin/env bash
set -eu

# Single process, FP32. Use a held-out REWARD_DATA manifest.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_grpo_distill_v3_3.py CommonVoice \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --temperature 1.5 \
    --reward_metric wer \
    --num_generations 6 \
    --reward_batches 8 \
    --policy_update_steps 4 \
    --qformer_layers 2 \
    --qformer_init_weight 0.1 \
    --sampling_temperature 1.0 \
    --policy_beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    "$@"
