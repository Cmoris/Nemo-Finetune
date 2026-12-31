#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

# 评估使用一张卡。将 MODEL_PATH 设为要评估的 student.nemo，默认评估 Canary Flash。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=1

# result_path 保存逐条预测，汇总指标写入同名的 .metrics.json。
# Windows 的部分 PyTorch 构建缺少 libuv。单进程评估可直接用当前解释器。
if [[ ${OS:-} == Windows_NT || ${1:-} == --dry-run ]]; then
    launcher=(python)
else
    launcher=(torchrun --standalone --nnodes=1 --nproc_per_node=1)
fi

"${launcher[@]}" evaluation.py \
    --model_path "${MODEL_PATH:-nvidia/canary-180m-flash}" \
    --test_data "${TEST_DATA:-dataset/testset/CommonVoice}" \
    --batch_size "${EVAL_BATCH_SIZE:-8}" \
    --num_workers "${NUM_WORKERS:-8}" \
    --language "${LANGUAGE_CODE:-en}" \
    --metric wer \
    --max_new_tokens 255 \
    --min_audio_len 0.5 \
    --max_audio_len 30 \
    --result_path "${RESULT_PATH:-results_commonvoice/canary-180m-flash.jsonl}" \
    "$@"
