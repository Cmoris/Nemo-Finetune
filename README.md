# NeMo Canary ASR 训练

微调、蒸馏学生、GRPO 策略和推理默认使用 [nvidia/canary-180m-flash](https://huggingface.co/nvidia/canary-180m-flash)。蒸馏教师默认使用 [nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2)，训练期间冻结。GRPO 的 KL 参考是训练开始时的 Flash 副本，设 `--beta 0` 可省去这份副本。普通微调和 GRPO 都可独立运行。

## 环境和模型

在项目根目录执行。可以使用现有的 `nemo` 环境。新环境先安装与本机 CUDA 匹配的 PyTorch 和 torchaudio，再安装 `python -m pip install -r requirements.txt`。本地验证环境为 Python 3.11、NeMo 3.0、PyTorch CPU。GPU 上可先从 `--batch_size 1 --lora_enable True --freeze_encoder True` 开始。

首次运行会从 Hugging Face 获取所需权重，已经缓存的权重可离线使用。可通过 `--student_model`（别名 `--base_model`、`--model`）和 `--teacher_model` 指定相应 Canary 的本地 .nemo 文件或已解包目录。Windows 首次加载时在当前项目的 `.canary_cache` 解包，每个不同检查点各占一份空间。没有训练进程时可清理该目录。

## 数据

支持 JSON、JSONL 逐行清单、清单目录或多个路径。每行可以使用原项目格式或 NeMo 清单格式。音频会转为 16 kHz 单声道。

```json
{"audio":{"path":"clips/sample.wav"},"sentence":"Hello world.","duration":2.7,"language":"en"}
{"audio_filepath":"clips/sample2.wav","text":"Good morning.","duration":3.4,"source_lang":"en"}
```

语言取样本字段，缺省使用 `--language en`。学生支持英语 en、德语 de、西班牙语 es、法语 fr。默认保留 0.5 至 30 秒的音频。目录模式扫描当前层的 .json 和 .jsonl。相对路径优先匹配当前工作目录，其次匹配清单目录。切片使用 audio.start_time / audio.end_time 或 NeMo 的 offset / duration，单位为秒。

可用 `tsv2json.py`、`trs2json.py` 转换数据。增强使用 `--augment_config_path configs/augmentation.json`，启用噪声增强时需设置 noise_dir。

## 常用命令

训练和评估预设见 [scripts/](scripts/README.md)。先用 `bash scripts/finetune.sh --dry-run` 查看实际命令。评估可使用 [eval.sh](scripts/eval.sh)（LibriSpeech）或 [eval_commonvoice.sh](scripts/eval_commonvoice.sh)（CommonVoice）。脚本末尾追加的参数会覆盖预设。

以下命令可直接在 PowerShell 中执行。把清单路径换成实际文件。先用 `--max_steps 1` 做小批量检查。

```powershell
python finetune.py --train_data data/train.jsonl --test_data data/dev.jsonl --output_dir outputs/sft --lora_enable True --freeze_encoder True
python train_distil.py --train_data data/train.jsonl --test_data data/dev.jsonl --lambda 0.5 --temperature 1.5 --output_dir outputs/kd
python train_grpo.py --base_model outputs/sft/checkpoint-100/student.nemo --train_data data/train.jsonl --num_generations 4 --reward_metric wer --loss_type cispo --output_dir outputs/grpo
python train_grpo_distill_v3_5.py --train_data data/train.jsonl --reward_data data/reward.jsonl --test_data data/dev.jsonl --num_generations 4 --teacher_loss_threshold 1.0
```

检查点编号是实际优化步数。每轮结束或达到 `--save_steps` 时导出 `student.nemo` 和 `state.pt`。LoRA 已合并进导出的学生，原始可训练参数、优化器、投影和策略状态在 state.pt。断点续训使用原训练入口、相同基座和 LoRA 配置，加上 `--resume_from_checkpoint outputs/sft/checkpoint-100`。继续下一阶段训练直接把 student.nemo 传给 `--student_model`。默认训练 3 轮，可指定 `--max_steps` 控制总步数。

```powershell
python infer.py sample.wav --model outputs/sft/checkpoint-100/student.nemo --language en
python evaluation.py --test_data data/test.jsonl --model outputs/sft/checkpoint-100/student.nemo --output_dir outputs/test
python compute_wer.py outputs/test/predictions.jsonl --bad_cases outputs/test/errors.jsonl --summary outputs/summary.md
python compute_teacher_loss.py --train_data data/train.jsonl --output_dir outputs/teacher_loss
```

评估输出 predictions.jsonl 和 metrics.json，WER/CER 为全语料编辑距离除以参考长度。教师统计输出的 teacher_loss_threshold 是有效目标 token 的平均负对数似然，可传给 Ada-KD、v3_4、v3_5。推理对长录音每 30 秒独立解码。

## 训练入口

| 入口 | 用法 |
| --- | --- |
| finetune.py、train.py | 全参数微调、冻结编码器或 LoRA |
| train_distil.py、train_ada_kd.py | 固定或自适应权重的参考文本蒸馏 |
| train_encoder_distil.py | 编码器时间对齐和隐藏维度 KL |
| train_onpolicy_distil.py、train_mixed_distil.py | 学生采样文本蒸馏、混合参考与采样文本 |
| train_grpo.py | 按音频分组采样，WER/CER 奖励，支持 GRPO 和 CISPO |
| train_rad.py | 通过奖励梯度加权采样前缀上的反向 KL，支持 simple 和 rad |
| train_counterfactual_kd.py、_beta.py、_beta_kappa.py | 按批次选择 KD 权重，支持离散枚举、Beta 分布和可学习浓度 |
| train_grpo_distill_v3.py、_3.py、_4.py、_5.py | Q-Former 的 Beta、交叉注意力 LogitNormal、Ada 奖励、Ada 先验 |
| train_grpo_distill_v3_encoder.py | 按声学片段预测编码器蒸馏权重 |
| train_grpo_encoder_distil.py | 用编码器特征预测解码器蒸馏权重 |
| probe_kd_weight.py、probe_kd_weight_wer.py | 比较候选权重做一步虚拟 AdamW 更新后的验证 CE 或 WER |

所有策略蒸馏入口都需要独立的 `--reward_data`。每个候选从同一组学生参数和优化器状态出发，临时更新一步并在奖励集贪心解码，随后恢复学生。策略按组内相对奖励学习。正式学生更新使用新策略给出的权重。策略蒸馏和 RAD 使用单进程 FP32、梯度累积 1。其余训练入口支持 torchrun，例如 `torchrun --standalone --nproc_per_node=2 finetune.py --train_data data/train.jsonl`。

## 两个分词器如何对齐

两个检查点分别构造 Canary 提示，最后一个提示位置预测第一个正文 token。监督损失覆盖正文与第一个 EOS，排除提示和补齐。教师使用统一词表，学生按语种分词。解码器蒸馏先比较双方已解码前缀，在相同文本边界上将候选 token 按下一个可见字符、词界、特殊符号和 EOS 汇总概率，再计算温度缩放的 KL。这个投影会合并同首字符的不同词片，属于跨词表近似。固定权重模式的 `--lambda` 表示参考 CE 权重。策略的动作表示蒸馏权重，学生独有的边界保留 CE。RAD 也在共同前缀上计算投影分布的反向 KL。

`python -m unittest test_canary` 可离线验证不同分词长度、词表编号置换、EOS 掩码、分组奖励和自适应蒸馏权重。


## ?????

- ????????? `--help` ????????????????????????????? training.py??????????????????????????????? Canary ???????
- `--freeze_encoder True` ????????`--lora_enable True` ??????????????? state.pt ??????? `python merge_lora.py --checkpoint outputs/sft/checkpoint-100 --output merged.nemo --freeze_encoder`???????????
- ???? Q-Former ?????????????????????????????? `--num_generations 2 --max_new_tokens 32 --batch_size 1`?????????????????????????????????????????????
- ???????????????Windows ??????????????? `--gradient_accumulation_steps` ???????????????? `--bf16 True` ? `--fp16 True`?
- ??????? Flash ????????????????????????????????? CPU ????????????? 1B ??????????????
