"""Shared NeMo training loop for Canary ASR."""
import argparse
import copy
import math
import os
import random
import shlex
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from canary import save_student, Audio, STUDENT, TEACHER, encode, generate, load_model, score
from distillation import TextBridge, ada_weight, ce_loss, distil_terms
from reinforcement import build_policy, group, learn_weight, rad_loss, rollout_loss
from rewards import edit_distance, normalize_text
from utils.reader import CustomDataset


def boolean(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("请使用 True 或 False")


def parse_args(mode, argv=None):
    p = argparse.ArgumentParser(description=f"NeMo Canary ASR · {mode}")
    add = p.add_argument
    add("--dry-run", action="store_true", help="检查参数并打印命令，跳过数据和模型加载")
    evaluating = mode in ("evaluation", "teacher_loss")
    if evaluating:
        add("--test_data", "--train_data", "--train_data_list_path", "--train_manifest",
            "--eval_data_list_path", "--eval_data", dest="train_data", nargs="+", required=True)
    else:
        add("--train_data", "--train_data_list_path", "--train_manifest", nargs="+", required=True)
        add("--test_data", "--eval_data_list_path", "--eval_data", nargs="+")
    add("--reward_data", nargs="+")
    add("--reward_batches", type=int, default=1)
    add("--student_model", "--base_model", "--model", "--model_path", default=STUDENT)
    add("--teacher_model", default=TEACHER)
    add("--output_dir", type=Path, default=Path("outputs") / mode)
    add("--language", default="en", choices=("en", "de", "es", "fr"))
    add("--augment_config_path", "--augmentation_config_path")
    add("--min_audio_len", type=float, default=0.5)
    add("--max_sentence", type=int, default=600)
    add("--max_audio_len", type=float, default=30)
    add("--learning_rate", "--lr", type=float, default=1e-6 if mode == "grpo" else 1e-5)
    add("--num_train_epochs", "--epochs", type=int, default=3)
    add("--per_device_train_batch_size", type=int, default=2)
    add("--per_device_eval_batch_size", type=int, default=2)
    batch_field = "per_device_eval_batch_size" if evaluating else "per_device_train_batch_size"
    add("--batch_size", dest=batch_field, type=int, default=argparse.SUPPRESS)
    if mode == "evaluation":
        add("--metric", choices=("wer", "cer", "both"), default="both")
        add("--result_path", type=Path, help="逐条预测的 JSONL 文件路径")
    add("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    add("--pin_memory", type=boolean, default=False)
    add("--num_workers", type=int, default=0)
    add("--gradient_accumulation_steps", type=int, default=1)
    add("--weight_decay", type=float, default=0.)
    add("--entropy_coef", type=float, default=0.)
    add("--qformer_init_weight", type=float, default=.5)
    add("--warmup_steps", type=int, default=0)
    add("--logging_steps", type=int, default=1)
    add("--eval_steps", type=int, default=0)
    add("--save_steps", type=int, default=0)
    add("--max_steps", "--num_iterations", "--num_updates", type=int)
    add("--max_grad_norm", type=float, default=1.)
    add("--seed", type=int, default=42)
    add("--fp16", type=boolean, default=False)
    add("--bf16", type=boolean, default=False)
    add("--lora_enable", type=boolean, default=False)
    add("--lora_rank", type=int, default=8)
    add("--lora_alpha", type=float, default=16.)
    add("--freeze_encoder", type=boolean, default=False)
    add("--resume_from_checkpoint", type=Path)
    add("--temperature", type=float, default=1.0 if mode == "grpo" else 1.5)
    add("--generation_temperature", type=float)
    add("--max_new_tokens", type=int, default=128)
    add("--num_generations", "--num_sampled_actions", type=int, default=4)
    add("--reward_metric", choices=("wer", "cer"), default="wer")
    add("--beta", type=float, default=.04)
    add("--epsilon", type=float, default=.2)
    add("--epsilon_high", type=float, default=5.)
    add("--loss_type", choices=("grpo", "cispo"), default="grpo")
    add("--lambda", "--alpha", "--loss_lambda", dest="ce_weight", type=float, default=.5)
    add("--on_policy_ratio", type=float, default=.5)
    add("--teacher_loss_threshold", type=float, default=1.)
    add("--k_start", type=float, default=8.)
    add("--k_end", type=float, default=-8.)
    add("--encoder_pool_stride", type=int, default=8)
    add("--encoder_kd_coef", type=float, default=1.)
    add("--actions", nargs="+", type=float, default=[0., .5, 1.])
    add("--beta_concentration", type=float, default=10.)
    add("--qformer_layers", type=int, default=2)
    add("--qformer_heads", type=int, default=4)
    add("--qformer_ffn_dim", type=int, default=1024)
    add("--qformer_model")
    add("--qformer_hidden_size", dest="policy_width", type=int, default=256)
    add("--max_tokens", type=int, default=640)
    add("--prior_mean", type=float, default=.5)
    add("--mean_reg", type=float, default=0.)
    add("--sampling_temperature", type=float, default=1.)
    add("--policy_learning_rate", "--policy_lr", type=float, default=1e-4)
    add("--policy_update_steps", type=int, default=1)
    add("--policy_beta", type=float)
    add("--ada_reward_coef", type=float, default=1.)
    add("--rad_variant", choices=("rad", "simple"), default="simple")
    add("--rad_coefficient", type=float, default=.1)
    add("--initial_weight", type=float, default=1.)
    add("--gamma", "--weight_learning_rate", type=float, default=3.)
    args = p.parse_args(argv)
    if not evaluating and args.test_data == [""]:
        args.test_data = None
    args.mode = mode
    if args.freeze_encoder and mode in ("encoder", "v3_encoder"):
        p.error("encoder KD requires a trainable encoder")
    args.kd_weight = 1 - args.ce_weight
    if args.policy_beta is None:
        args.policy_beta = args.beta
    if args.generation_temperature is None:
        args.generation_temperature = args.temperature if mode == "grpo" else 1.
    args.world = int(os.environ.get("WORLD_SIZE", 1))
    args.rank = int(os.environ.get("RANK", 0))
    args.policy = mode in (
        "v3", "v3_3", "v3_4", "v3_5", "v3_encoder", "grpo_encoder",
        "counterfactual", "beta", "kappa",
    )
    if args.num_workers < 0 or args.warmup_steps < 0 or min(args.beta, args.epsilon, args.policy_beta) < 0:
        p.error("workers/warmup/beta/epsilon must be non-negative")
    if not 0 < args.prior_mean < 1 or not 0 < args.qformer_init_weight < 1:
        p.error("qformer_init_weight must be in (0,1)")
    if min(args.qformer_heads, args.qformer_layers, args.qformer_ffn_dim, args.max_grad_norm) <= 0:
        p.error("policy dimensions and max_grad_norm must be positive")
    if args.encoder_pool_stride < 1 or args.max_tokens < 1 or args.policy_width % args.qformer_heads:
        p.error("invalid encoder stride, max_tokens or policy width")
    if args.mode == "v3_5" and args.qformer_init_weight != .5:
        p.error("v3_5 requires --qformer_init_weight 0.5")
    if args.policy and args.reward_data and set(args.reward_data) & set(args.train_data):
        p.error("reward_data and train_data must be separate")
    if args.policy and not args.reward_data:
        p.error("策略蒸馏需要独立的 --reward_data")
    if args.policy or mode == "rad":
        if args.world > 1 or args.gradient_accumulation_steps != 1 or args.fp16 or args.bf16:
            p.error("虚拟更新和 RAD 使用单进程 FP32，gradient_accumulation_steps=1")
    if min(args.num_train_epochs, args.per_device_train_batch_size, args.per_device_eval_batch_size,
           args.gradient_accumulation_steps, args.logging_steps, args.max_new_tokens,
           args.encoder_pool_stride, args.reward_batches, args.policy_update_steps, args.learning_rate, args.lora_rank, args.lora_alpha,
           args.temperature, args.generation_temperature, args.beta_concentration) <= 0:
        p.error("训练步数、批量、学习率和温度必须大于 0")
    if args.sampling_temperature <= 0 or args.num_generations < 2 or (args.max_steps is not None and args.max_steps < 1):
        p.error("num_generations >= 2，max_steps >= 1")
    if not all(0 <= x <= 1 for x in [*args.actions, args.ce_weight, args.on_policy_ratio]):
        p.error("权重范围为 [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    if args.fp16 and args.bf16 or (args.fp16 or args.bf16) and args.device != "cuda":
        p.error("混合精度需要 CUDA，fp16 和 bf16 只能选一个")
    return args


def preview(args, argv=None):
    if not args.dry_run:
        return False
    if args.rank == 0:
        command = sys.argv if argv is None else [sys.argv[0], *argv]
        print(shlex.join([sys.executable, *command]))
    return True


def loader(paths, args, training=False):
    data = CustomDataset(paths, language=args.language, min_duration=args.min_audio_len,
                         max_duration=args.max_audio_len, max_sentence=args.max_sentence,
                         augment_config_path=args.augment_config_path if training else None)
    if not data:
        raise ValueError(f"过滤后没有有效样本 {paths}")
    sampler = DistributedSampler(data, args.world, args.rank, shuffle=True, seed=args.seed) if training else None
    size = args.per_device_train_batch_size if training else args.per_device_eval_batch_size
    return DataLoader(data, batch_size=size, sampler=sampler, num_workers=args.num_workers, pin_memory=args.pin_memory, collate_fn=list)


def batches(loader, device):
    for samples in loader:
        yield Audio.batch(samples, device)


def repeat(loader, device):
    while True:
        yield from batches(loader, device)


@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    errors = units = tokens = nll = 0
    for batch in data:
        memory = encode(model, batch)
        preds = generate(model, batch, memory, args.max_new_tokens, greedy=True).texts
        for ref, hyp in zip(batch.texts, preds):
            ref, hyp = normalize_text(ref), normalize_text(hyp)
            if args.reward_metric == "wer":
                ref, hyp = ref.split(), hyp.split()
            else:
                ref, hyp = "".join(ref.split()), "".join(hyp.split())
            errors += edit_distance(ref, hyp)
            units += len(ref)
        losses = torch.cat(score(model, batch, memory=memory).nll)
        nll += losses.sum().item()
        tokens += len(losses)
    return errors / max(units, 1), nll / max(tokens, 1)


class Trainer:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.student = load_model(args.student_model, device)
        if args.freeze_encoder:
            self.student.encoder.requires_grad_(False)
        if args.lora_enable:
            from adapters import enable_lora
            enable_lora(self.student, args.lora_rank, args.lora_alpha, args.freeze_encoder)
        self.teacher = self.reference = self.projection = self.policy = None
        self.policy_ref = self.policy_opt = self.bridge = None
        if args.mode == "grpo" and args.beta:
            self.reference = load_model(args.student_model, device, frozen=True)
        if args.mode not in ("sft", "grpo"):
            self.teacher = load_model(args.teacher_model, device, frozen=True)
            if args.mode in ("encoder", "v3_encoder"):
                self.projection = torch.nn.Linear(self.student.cfg.head.hidden_size,
                                                  self.teacher.cfg.head.hidden_size, device=device)
            else:
                self.bridge = TextBridge(self.student.tokenizer, self.teacher.tokenizer, device)
        if args.policy:
            self.policy = build_policy(args, self.student, self.teacher, device)
            self.policy_ref = copy.deepcopy(self.policy).requires_grad_(False).eval()
            self.policy_opt = torch.optim.AdamW(self.policy.parameters(), lr=args.policy_learning_rate)
        params = [p for p in self.student.parameters() if p.requires_grad]
        if self.projection is not None:
            params.extend(self.projection.parameters())
        self.params = params
        self.optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
        self.modules = dict(student=self.student, optimizer=self.optimizer, scaler=self.scaler,
                            projection=self.projection, policy=self.policy, policy_ref=self.policy_ref,
                            policy_opt=self.policy_opt)
        self.step = 0
        if args.world > 1:
            # NeMo consumes RNG during restoration. Explicitly synchronize all
            # parameters, including LoRA and the encoder projection.
            for submodule in (self.student, self.projection):
                if submodule is not None:
                    for parameter in submodule.parameters():
                        dist.broadcast(parameter.detach(), 0)
        if args.resume_from_checkpoint:
            self.restore(args.resume_from_checkpoint)

    def loss(self, batch, rewards):
        a, model = self.args, self.student
        model.train(a.mode not in ("grpo", "rad") and not a.policy)
        if a.freeze_encoder:
            model.encoder.eval()
        if a.mode == "sft":
            return ce_loss(score(model, batch))
        if a.mode == "grpo":
            return rollout_loss(model, self.reference, batch, a)

        def terms():
            return distil_terms(model, self.teacher, batch, self.bridge, a, self.projection)

        if a.mode in ("mixed", "onpolicy"):
            return terms()
        if a.mode == "rad":
            model.eval()
            with torch.no_grad():
                memory = tuple(x.repeat_interleave(a.num_generations, 0) for x in encode(model, batch))
                batch = group(batch, a.num_generations)
                actor = generate(model, batch, memory, a.max_new_tokens, a.generation_temperature)
                del memory

            def token_loss():
                return distil_terms(model, self.teacher, batch, self.bridge, a, sampled=actor.texts)

            return rad_loss(model, self.optimizer, token_loss, batch, next(rewards), a, actor)
        if a.policy:
            meta = [next(rewards) for _ in range(a.reward_batches)]

            def reward():
                return -evaluate(model, meta, a)[0]

            weight = learn_weight(self.policy, self.policy_ref, self.optimizer, self.policy_opt, terms, reward, a)
            if self.projection is not None:
                weight = weight * a.encoder_kd_coef
            return terms().loss(weight)
        losses = terms()
        weight = ada_weight(losses.difficulty, a) if a.mode == "ada" else a.kd_weight
        return losses.loss(weight)

    def checkpoint(self, epoch, offset):
        folder = self.args.output_dir / f"checkpoint-{self.step}"
        folder.mkdir(parents=True, exist_ok=True)
        save_student(self.student, self.args.student_model, folder / "student.nemo")
        state = {k: v.state_dict() for k, v in self.modules.items() if v is not None}
        algorithm, keys, pos, has_gauss, cached = np.random.get_state()
        state["numpy_rng"] = (algorithm, keys.tolist(), pos, has_gauss, cached)
        state.update(mode=self.args.mode, step=self.step, epoch=epoch, offset=offset,
                     rng=torch.get_rng_state(), python_rng=random.getstate(),
                     cuda_rng=torch.cuda.get_rng_state() if self.device.type == "cuda" else None)
        from uuid import uuid4

        staging = folder / f".{uuid4().hex}.pt"
        try:
            torch.save(state, staging)
            staging.replace(folder / "state.pt")
        finally:
            staging.unlink(missing_ok=True)
        if self.projection is not None:
            torch.save(self.projection.state_dict(), folder / "encoder_kd_projection.pt")
        if hasattr(self.policy, "save_pretrained"):
            self.policy.save_pretrained(folder)
        print(f"saved {folder}")

    def restore(self, path):
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        if state["mode"] != self.args.mode:
            raise ValueError("断点的训练模式与本次不一致")
        for key, module in self.modules.items():
            if module is not None:
                module.load_state_dict(state[key])
        self.step = state["step"]
        self.position = (state["epoch"], state["offset"])
        if "numpy_rng" in state:
            algorithm, keys, *rest = state["numpy_rng"]
            np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), *rest))
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
        if self.device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])

    def update(self):
        self.scaler.unscale_(self.optimizer)
        if self.args.world > 1:
            for p in self.params:
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad.div_(self.args.world)
        torch.nn.utils.clip_grad_norm_(self.params, self.args.max_grad_norm, error_if_nonfinite=not self.args.fp16)
        previous = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.get_scale() >= previous:
            self.step += 1

    def train(self, data, valid, rewards):
        a = self.args
        accumulation = a.gradient_accumulation_steps
        per_epoch = math.ceil(len(data) / accumulation)
        total = a.max_steps or a.num_train_epochs * per_epoch
        first, skip = getattr(self, "position", (0, 0))
        for epoch in range(first, math.ceil(total / per_epoch)):
            data.sampler.set_epoch(epoch)
            for i, samples in enumerate(data):
                if epoch == first and i < skip:
                    continue
                if self.step >= total:
                    return
                a.progress = self.step / max(total - 1, 1)
                lr = a.learning_rate * min(1., (self.step + 1) / max(1, a.warmup_steps))
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                batch = Audio.batch(samples, self.device)
                count = min(accumulation, len(data) - (i // accumulation) * accumulation)
                with torch.autocast(self.device.type, enabled=a.fp16 or a.bf16,
                                    dtype=torch.float16 if a.fp16 else torch.bfloat16):
                    loss = self.loss(batch, rewards)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"step={self.step} loss={loss.item()}")
                self.scaler.scale(loss / count).backward()
                if (i + 1) % accumulation and i + 1 < len(data):
                    continue
                self.update()
                last = i + 1 == len(data) or self.step >= total
                if a.rank == 0:
                    if self.step % a.logging_steps == 0:
                        print(f"epoch={epoch+1} step={self.step}/{total} loss={loss.item():.5f}")
                    if valid and (last or a.eval_steps and self.step % a.eval_steps == 0):
                        error, nll = evaluate(self.student, batches(valid, self.device), a)
                        print(f"eval_loss={nll:.5f} {a.reward_metric}={error:.5f}")
                    if last or a.save_steps and self.step % a.save_steps == 0:
                        self.checkpoint(epoch, i + 1)
                if a.world > 1:
                    dist.barrier()


def main(mode="sft", argv=None):
    a = parse_args(mode, argv)
    if preview(a, argv):
        return
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0))) if a.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if a.world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" and os.name != "nt" else "gloo")
    try:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        train = loader(a.train_data, a, True)
        valid = loader(a.test_data, a) if a.test_data else None
        rewards = repeat(loader(a.reward_data, a) if a.reward_data else train, device)
        trainer = Trainer(a, device)
        trainer.train(train, valid, rewards)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
