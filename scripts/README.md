# Canary 训练启动脚本

在项目根目录用 Bash 执行。激活安装了 NeMo 的 Python 环境后，可先加 `--dry-run` 查看完整命令，加 `--help` 查看训练参数。脚本从项目根目录解析相对路径，支持从其他目录用绝对路径启动。

```bash
bash scripts/finetune.sh --dry-run

# 自定义清单；也可以只设置一次环境变量，供多个脚本复用
export TRAIN_DATA="data/train.jsonl"
export TEST_DATA="data/dev.jsonl"
export REWARD_DATA="data/reward.jsonl"
bash scripts/finetune.sh --lora_enable True --freeze_encoder True --max_steps 100
bash scripts/train_distill.sh --lambda 0.5
bash scripts/train_grpo.sh --student_model outputs/LibriSpeech/finetune/checkpoint-100/student.nemo
bash scripts/train_grpo_distill_v3.sh --num_generations 2 --reward_batches 1
```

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

[launch.py](launch.py) 集中配置路径、模型和进程数。脚本末尾追加的命令行参数优先级最高。

- `STUDENT_MODEL` 默认 `nvidia/canary-180m-flash`，可指向微调后的 `.nemo`。GRPO 使用同一基座初始化策略和冻结参考。
- `TEACHER_MODEL` 默认 `nvidia/canary-1b-v2`，仅在蒸馏训练中加载。
- `OUTPUT_DIR` 默认 `outputs/<数据集>/<方法>`。续训可追加 `--resume_from_checkpoint <检查点目录>`。
- `BATCH_SIZE`、`EVAL_BATCH_SIZE`、`EPOCHS`、`NUM_WORKERS`、`LANGUAGE_CODE` 分别控制每卡训练和评估批量、轮数、数据加载进程数和语言。默认语言为英语，支持 en、de、es、fr。
- `NPROC_PER_NODE` 默认为 1。策略蒸馏和 RAD 要求单进程 FP32、梯度累积 1。其他入口可用 `CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash scripts/finetune.sh`。可用 `PYTHON` 指定解释器路径。
- Windows 使用 Git Bash，Linux 使用 Bash。脚本使用 LF 换行。
