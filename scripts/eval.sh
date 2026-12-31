#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 评估使用一张卡。将 MODEL_PATH 设为要评估的 student.nemo，默认评估 Canary Flash。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1

# result_path 保存逐条预测，汇总指标写入同名的 .metrics.json。
python evaluation.py \
    --model_path "${MODEL_PATH:-nvidia/canary-180m-flash}" \
    --test_data "${TEST_DATA:-dataset/testset/LibriSpeech}" \
    --batch_size "${EVAL_BATCH_SIZE:-16}" \
    --num_workers "${NUM_WORKERS:-2}" \
    --language "${LANGUAGE_CODE:-en}" \
    --metric wer \
    --max_new_tokens 255 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --result_path "${RESULT_PATH:-results/canary-180m-flash.jsonl}" \
    "$@"
