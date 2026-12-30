#!/usr/bin/env bash
set -eu

# Single process, FP32. Use a held-out REWARD_DATA manifest.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_grpo_distill_v3_encoder.py LibriSpeech \
    --learning_rate 2e-6 \
    --policy_learning_rate 1e-4 \
    --temperature 1.5 \
    --reward_metric wer \
    --num_generations 4 \
    --reward_batches 8 \
    --policy_update_steps 1 \
    --qformer_layers 1 \
    --qformer_init_weight 0.1 \
    --sampling_temperature 3.0 \
    --encoder_pool_stride 10 \
    --encoder_kd_coef 1.0 \
    --policy_beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    "$@"
