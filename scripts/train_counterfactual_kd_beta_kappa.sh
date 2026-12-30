#!/usr/bin/env bash
set -eu

# Single process, FP32. Use a held-out REWARD_DATA manifest.
exec "${PYTHON:-python}" "$(dirname "$0")/launch.py" train_counterfactual_kd_beta_kappa.py LibriSpeech \
    --learning_rate 1e-5 \
    --policy_learning_rate 1e-3 \
    --temperature 1.5 \
    --reward_metric wer \
    --num_generations 4 \
    --prior_mean 0.5 \
    --beta_concentration 10 \
    --mean_reg 1.0 \
    --entropy_coef 0.01 \
    "$@"
