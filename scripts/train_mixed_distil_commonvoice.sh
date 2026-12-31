#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单机双卡。单卡运行时将 CUDA_VISIBLE_DEVICES 设为 0，NPROC_PER_NODE 设为 1。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export OMP_NUM_THREADS=1

# on_policy_ratio 控制学生生成文本的比例；其余使用参考转写。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
# Windows 单进程和参数预览直接运行 Python，无需创建分布式进程组。
if [[ ${1:-} == --dry-run || ${NPROC_PER_NODE:-} == 1 || ( ${OS:-} == Windows_NT && -z ${NPROC_PER_NODE:-} ) ]]; then
    launcher=(python)
else
    launcher=(torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}")
fi

"${launcher[@]}" train_mixed_distil.py \
    --teacher_model "${TEACHER_MODEL:-nvidia/canary-1b-v2}" \
    --student_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --lora_enable False \
    --train_data "${TRAIN_DATA:-dataset/trainset/CommonVoice/train.json}" \
    --test_data "${TEST_DATA-dataset/devset/CommonVoice}" \
    --output_dir "${OUTPUT_DIR:-outputs/CommonVoice/mixed_distil}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-2}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-2}" \
    --gradient_accumulation_steps 2 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 1e-4 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 50000 \
    --save_steps 50000 \
    --logging_steps 100 \
    --lambda 0.5 \
    --temperature 1.5 \
    --on_policy_ratio 0.5 \
    --generation_temperature 1.0 \
    --max_new_tokens 128 \
    "$@"
