#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 单机双卡。单卡运行时将 CUDA_VISIBLE_DEVICES 设为 0，NPROC_PER_NODE 设为 1。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export OMP_NUM_THREADS=1

# 可将 base_model 改为微调导出的 student.nemo，策略与冻结参考从同一模型初始化。
# 断点续训时追加 --resume_from_checkpoint <output_dir>/checkpoint-<步数>。
# Windows 单进程和参数预览直接运行 Python，无需创建分布式进程组。
if [[ ${1:-} == --dry-run || ${NPROC_PER_NODE:-} == 1 || ( ${OS:-} == Windows_NT && -z ${NPROC_PER_NODE:-} ) ]]; then
    launcher=(python)
else
    launcher=(torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}")
fi

"${launcher[@]}" train_grpo.py \
    --base_model "${STUDENT_MODEL:-nvidia/canary-180m-flash}" \
    --lora_enable False \
    --train_data "${TRAIN_DATA:-dataset/trainset/CommonVoice/train.json}" \
    --test_data "${TEST_DATA-dataset/devset/CommonVoice}" \
    --output_dir "${OUTPUT_DIR:-outputs/CommonVoice/grpo}" \
    --language "${LANGUAGE_CODE:-en}" \
    --per_device_train_batch_size "${BATCH_SIZE:-2}" \
    --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-2}" \
    --gradient_accumulation_steps 1 \
    --num_workers "${NUM_WORKERS:-0}" \
    --learning_rate 1e-6 \
    --num_train_epochs "${EPOCHS:-3}" \
    --fp16 False \
    --bf16 False \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --eval_steps 50000 \
    --save_steps 50000 \
    --logging_steps 100 \
    --loss_type cispo \
    --reward_metric wer \
    --num_generations 4 \
    --max_new_tokens 128 \
    --temperature 1.0 \
    --beta 0.04 \
    --epsilon 0.2 \
    --epsilon_high 5.0 \
    "$@"
