#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单机单卡。按需修改 GPU 编号和下方训练参数。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1

# k 由正变负，逐步把蒸馏重点从简单样本移到困难样本。
# teacher_loss_threshold 是初值，建议用 compute_teacher_loss.py 测量本训练集的教师 CE 均值。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
python train_ada_kd.py \
    --teacher_model "${TEACHER_MODEL:-nvidia/canary-1b-v2}" \
    --student_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --lora_enable False \
    --train_data "${TRAIN_DATA:-dataset/trainset/CommonVoice/train.json}" \
    --test_data "${TEST_DATA-dataset/devset/CommonVoice}" \
    --output_dir "${OUTPUT_DIR:-outputs/CommonVoice/ada_kd}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-2}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-2}" \
    --gradient_accumulation_steps 1 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 1e-4 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 1000 \
    --save_steps 1000 \
    --logging_steps 100 \
    --lambda 0.5 \
    --temperature 1.5 \
    --teacher_loss_threshold 1.0 \
    --k_start 8.0 \
    --k_end -8.0 \
    "$@"
