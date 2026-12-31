#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 策略虚拟更新使用单进程 FP32，梯度累积为 1。奖励集、训练集和验证集须分开。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# 同时学习 Beta 分布的均值和浓度。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
# 可用 --reward_data 指定独立的奖励清单。
python train_counterfactual_kd_beta_kappa.py \
    --teacher_model "${TEACHER_MODEL:-nvidia/canary-1b-v2}" \
    --student_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --train_data "${TRAIN_DATA:-dataset/trainset/LibriSpeech}" \
    --reward_data "${REWARD_DATA:-dataset/devset/LibriSpeech/dev-clean.json}" \
    --test_data "${TEST_DATA-dataset/devset/LibriSpeech/dev-other.json}" \
    --output_dir "${OUTPUT_DIR:-outputs/LibriSpeech/counterfactual_kd_beta_kappa}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-2}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-2}" \
    --gradient_accumulation_steps 1 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 1e-5 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 5000 \
    --save_steps 5000 \
    --logging_steps 100 \
    --policy_learning_rate 1e-3 \
    --temperature 1.5 \
    --reward_metric wer \
    --num_generations 4 \
    --prior_mean 0.5 \
    --beta_concentration 10 \
    --mean_reg 1.0 \
    --entropy_coef 0.01 \
    --max_new_tokens 128 \
    --reward_batches 1 \
    "$@"
