# Canary 训练和评估脚本

每个 `.sh` 都在文件内列出 GPU、Python 入口、模型、数据路径和超参数。激活安装了 NeMo 的 Python 环境后，可直接修改脚本，或在命令末尾追加参数覆盖预设。脚本会切换到项目根目录，相对路径以项目根目录为准。

```bash
bash scripts/finetune.sh --dry-run
bash scripts/train_distill.sh --help

# 自定义清单；也可以只设置一次环境变量，供多个脚本复用
export TRAIN_DATA="data/train.jsonl"
export TEST_DATA="data/dev.jsonl"
export REWARD_DATA="data/reward.jsonl"
bash scripts/finetune.sh --lora_enable True --freeze_encoder True --max_steps 100
bash scripts/train_distill.sh --lambda 0.5
bash scripts/train_grpo.sh --student_model outputs/LibriSpeech/finetune/checkpoint-100/student.nemo
bash scripts/train_grpo_distill_v3.sh --num_generations 2 --reward_batches 1
```

## 评估

[`eval.sh`](eval.sh) 默认读取 `dataset/testset/LibriSpeech`，[`eval_commonvoice.sh`](eval_commonvoice.sh) 默认读取 `dataset/testset/CommonVoice`。两者默认使用预训练的 Canary Flash。要评估微调后的模型，传入已导出的 `student.nemo`。

```bash
bash scripts/eval.sh --model_path outputs/LibriSpeech/finetune/checkpoint-100/student.nemo \
    --test_data data/test.jsonl --result_path results/finetune.jsonl

bash scripts/eval_commonvoice.sh --model_path outputs/CommonVoice/grpo/checkpoint-100/student.nemo \
    --test_data data/cv_test.jsonl --result_path results_commonvoice/grpo.jsonl
```

`--metric` 默认使用 `wer`，也可选 `cer` 或 `both`。例如 `--result_path results/finetune.jsonl` 会写入逐条转写和汇总文件 `results/finetune.metrics.json`。可用 `MODEL_PATH`、`TEST_DATA`、`RESULT_PATH`、`EVAL_BATCH_SIZE` 和 `NUM_WORKERS` 覆盖脚本中的评估预设。

## 默认路径

| 脚本 | 训练集 | 奖励集 | 验证集 |
| --- | --- | --- | --- |
| `train.sh` | dataset/train.json | — | dataset/test.json |
| LibriSpeech | dataset/trainset/LibriSpeech | — | dataset/devset/LibriSpeech |
| LibriSpeech 策略蒸馏 | 同上 | dataset/devset/LibriSpeech/dev-clean.json | dataset/devset/LibriSpeech/dev-other.json |
| `*_commonvoice.sh` | dataset/trainset/CommonVoice/train.json | — | dataset/devset/CommonVoice |
| CommonVoice 策略蒸馏 | dataset/trainset/CommonVoice/train_80.json | dataset/trainset/CommonVoice/val_20.json | dataset/devset/CommonVoice/dev.json |

策略蒸馏包括反事实 KD 和 GRPO 蒸馏。请将奖励样本与学生训练、最终评测样本分开。已有自己的清单时，可直接用 `--train_data`、`--reward_data`、`--test_data` 覆盖路径。设置 `TEST_DATA=""` 可关闭验证。

## 入口

| 任务 | 脚本 |
| --- | --- |
| 微调 | `train.sh`、`finetune.sh` |
| 标准蒸馏 | `train_distill.sh` 和 `train_distil.sh` 都调用 `train_distil.py` |
| 其他蒸馏 | `train_ada_kd.sh`、`train_encoder_distil.sh`、`train_mixed_distil.sh`、`train_onpolicy_distil.sh` |
| 强化学习 | `train_grpo.sh`、`train_rad.sh` |
| 反事实蒸馏 | `train_counterfactual_kd.sh`、`train_counterfactual_kd_beta.sh`、`train_counterfactual_kd_beta_kappa.sh` |
| 解码器策略 | `train_grpo_distill_v3.sh`、`train_grpo_distill_v3_3.sh`、`train_grpo_distill_v3_4.sh`、`train_grpo_distill_v3_5.sh` |
| 编码器策略 | `train_grpo_distill_v3_encoder.sh`、`train_grpo_encoder_distil.sh` |

带 `_commonvoice` 后缀的脚本使用 CommonVoice 清单与独立输出目录。Ada-KD、v3_4 和 v3_5 的 `--teacher_loss_threshold 1.0` 是初值。用 `python compute_teacher_loss.py --train_data data/train.jsonl` 测量当前教师在训练集上的均值后，可在启动时覆盖。

## 常用设置

`--dry-run` 放在脚本名后作为第一个参数，可检查入口参数并打印命令，跳过模型和数据加载。

- `STUDENT_MODEL` 默认 `nvidia/canary-180m-flash`，可指向微调后的 `.nemo`。GRPO 使用同一基座初始化策略和冻结参考。
- `TEACHER_MODEL` 默认 `nvidia/canary-1b-v2`，仅在蒸馏训练中加载。
- `OUTPUT_DIR` 默认 `outputs/<数据集>/<方法>`。续训可追加 `--resume_from_checkpoint <检查点目录>`。
- `BATCH_SIZE`、`EVAL_BATCH_SIZE`、`EPOCHS`、`NUM_WORKERS`、`LANGUAGE_CODE` 分别控制每卡训练和评估批量、轮数、数据加载进程数和语言。默认语言为英语，支持 en、de、es、fr。
- 含 `torchrun` 的双卡训练脚本在 Linux 默认使用两张卡，在 Windows 默认用 Python 单进程运行。Linux 单卡示例为 `CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/finetune.sh`。策略蒸馏和 RAD 使用单进程 FP32、梯度累积 1。
- Windows 使用 Git Bash，Linux 使用 Bash。脚本使用 LF 换行，`python` 和 `torchrun` 取自当前激活的环境。
