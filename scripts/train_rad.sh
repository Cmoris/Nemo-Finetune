#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# RAD 使用单进程 FP32、梯度累积 1。显存不足时可冻结编码器，或改用 simple。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1

# 每条音频采样 num_generations 条转写，完全匹配参考的奖励为 1。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
python train_rad.py \
    --teacher_model "${TEACHER_MODEL:-nvidia/canary-1b-v2}" \
    --student_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --lora_enable True \
    --train_data "${TRAIN_DATA:-dataset/trainset/LibriSpeech}" \
    --test_data "${TEST_DATA-dataset/devset/LibriSpeech}" \
    --output_dir "${OUTPUT_DIR:-outputs/LibriSpeech/rad}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-1}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-1}" \
    --gradient_accumulation_steps 1 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 1e-6 \
    --warmup_steps 0 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --logging_steps 10 \
    --rad_variant rad \
    --rad_coefficient 0.1 \
    --initial_weight 0.0 \
    --num_generations 4 \
    --max_new_tokens 128 \
    "$@"
