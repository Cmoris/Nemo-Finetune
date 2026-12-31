#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 策略虚拟更新使用单进程 FP32，梯度累积为 1。奖励集、训练集和验证集须分开。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=GNU

# 同时使用虚拟更新后的 WER 和 Ada-KD 权重偏差计算奖励。
# teacher_loss_threshold 是初值，建议用 compute_teacher_loss.py 测量本训练集的教师 CE 均值。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
# CommonVoice：train_80 用于训练，val_20 用于奖励，dev 用于验证。
# 可用 --reward_data 指定独立的奖励清单。
python train_grpo_distill_v3_4.py \
    --teacher_model "${TEACHER_MODEL:-nvidia/canary-1b-v2}" \
    --student_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --train_data "${TRAIN_DATA:-dataset/trainset/CommonVoice/train_80.json}" \
    --reward_data "${REWARD_DATA:-dataset/trainset/CommonVoice/val_20.json}" \
    --test_data "${TEST_DATA-dataset/devset/CommonVoice/dev.json}" \
    --output_dir "${OUTPUT_DIR:-outputs/CommonVoice/grpo_distill_v3_4}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-2}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-2}" \
    --gradient_accumulation_steps 1 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 2e-6 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 5000 \
    --save_steps 5000 \
    --logging_steps 10 \
    --policy_learning_rate 1e-4 \
    --temperature 1.5 \
    --reward_metric wer \
    --num_generations 4 \
    --reward_batches 8 \
    --policy_update_steps 1 \
    --max_tokens 640 \
    --qformer_hidden_size 256 \
    --qformer_layers 1 \
    --qformer_heads 4 \
    --qformer_ffn_dim 1024 \
    --qformer_init_weight 0.1 \
    --sampling_temperature 3.0 \
    --ada_reward_coef 1.0 \
    --policy_beta 0.04 \
    --epsilon 0.2 \
    --entropy_coef 0.01 \
    --teacher_loss_threshold 1.0 \
    --k_start 8.0 \
    --k_end -8.0 \
    --max_new_tokens 128 \
    "$@"
