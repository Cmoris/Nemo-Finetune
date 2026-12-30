"""Cross-tokenizer distillation for the two Canary checkpoints."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from canary import encode, generate, score


def ce_loss(scores):
    return torch.cat(scores.nll).mean()


def boundaries(tok, ids):
    """Index by decoded prefix. Keep the last boundary for empty pieces."""
    result = {"": 0}
    for i in range(1, len(ids)):
        result[tok.ids_to_text(ids[:i]).strip()] = i
    return result


class TextBridge:
    """Project distributions onto the next visible character plus EOS/space/special."""
    def __init__(self, student, teacher, device):
        self.student = student
        self.teacher = teacher
        symbols = {}

        def indices(tok):
            groups = []
            for i, piece in enumerate(tok.vocab):
                if i == tok.eos_id:
                    key = "EOS"
                elif not piece or piece.startswith("<"):
                    key = "special"
                else:
                    key = piece.lstrip("▁")[:1] or " "
                groups.append(symbols.setdefault(key, len(symbols)))
            return torch.tensor(groups, device=device)

        self.sid = indices(student)
        self.tid = indices(teacher)
        self.size = len(symbols)

    def project(self, logp, index, temperature):
        probs = (logp[..., :len(index)].float() / temperature).softmax(-1)
        groups = probs.new_zeros(len(probs), self.size)
        return groups.scatter_add(1, index.expand_as(probs), probs)

    def align(self, student, teacher, temperature):
        rows, scols, tcols = [], [], []
        for i, (s, t) in enumerate(zip(student.tokens, teacher.tokens)):
            sb = boundaries(self.student, s)
            tb = boundaries(self.teacher, t)
            for prefix in sorted(sb.keys() & tb.keys()):
                rows.append(i)
                scols.append(sb[prefix])
                tcols.append(tb[prefix])
        device = student.logp.device
        r, s, t = [torch.tensor(ids, device=device) for ids in (rows, scols, tcols)]
        ps = self.project(student.logp[r, s], self.sid, temperature)
        pt = self.project(teacher.logp[r, t], self.tid, temperature)
        kl = F.kl_div(ps.clamp_min(1e-30).log(), pt, reduction="none").sum(-1).clamp_min(0)
        return r, s, t, temperature ** 2 * kl


@dataclass
class Terms:
    ce: torch.Tensor
    kd: torch.Tensor
    mask: torch.Tensor
    student: torch.Tensor
    teacher: torch.Tensor
    difficulty: torch.Tensor
    additive: bool = False
    aligned: torch.Tensor | None = None

    def loss(self, weight):
        if self.aligned is not None:
            if isinstance(weight, float):
                return (1 - weight) * self.ce[self.mask].mean() + weight * self.kd[self.aligned].mean()
            weight = weight * self.aligned
        ce = self.ce if self.additive else self.ce * (1 - weight)
        return (ce + self.kd * weight)[self.mask].mean()


def ada_weight(difficulty, args):
    k = args.k_start + (args.k_end - args.k_start) * args.progress
    z = k * (difficulty - args.teacher_loss_threshold) / 2
    return torch.exp(-torch.exp(z.clamp(-80, 80)))[:, None]


def encoder_terms(sm, tm, projection, ce, args):
    states, valid = sm
    targets, teacher_valid = tm
    source, dest, costs = [], [], []
    for x, y, n, m in zip(states, targets, valid.sum(1), teacher_valid.sum(1)):
        x, y = x[:int(n)].float(), y[:int(m)].float()
        y = F.interpolate(y.T[None], size=len(x), mode="linear", align_corners=False)[0].T
        if args.mode == "encoder":
            temp = args.temperature
            kd = F.kl_div((projection(x) / temp).log_softmax(-1), (y / temp).softmax(-1),
                          reduction="none").sum(-1) * temp ** 2
        else:
            kd = (projection(x) - y).square().mean(-1)
        for seq, target in ((x, source), (y, dest), (kd, costs)):
            target.append(torch.stack([part.mean(0) for part in seq.split(args.encoder_pool_stride)]))
    mask = pad_sequence([torch.ones_like(c, dtype=torch.bool) for c in costs], batch_first=True)
    return Terms(ce.expand_as(mask), pad_sequence(costs, batch_first=True), mask,
                 pad_sequence(source, batch_first=True), pad_sequence(dest, batch_first=True),
                 ce.detach().expand(len(states)), additive=args.mode != "encoder")


def distil_terms(student, teacher, batch, bridge, args, projection=None, sampled=None):
    sm = encode(student, batch)
    with torch.no_grad():
        tm = encode(teacher, batch)
    if projection is not None:
        return encoder_terms(sm, tm, projection, ce_loss(score(student, batch, memory=sm)), args)

    texts = batch.texts
    if sampled is not None:
        texts = sampled
    elif args.mode in ("onpolicy", "mixed"):
        texts = generate(student, batch, sm, args.max_new_tokens, args.generation_temperature).texts
    stu = score(student, batch, texts, sm)
    with torch.no_grad():
        tea = score(teacher, batch, texts, tm)
    r, s, t, kl = bridge.align(stu, tea, args.temperature)
    if args.mode == "rad":
        # Reverse KL on the projected alphabet, at the same sampled prefixes
        # throughout the inner update, alignment calculation and final update.
        ps = bridge.project(stu.logp[r, s], bridge.sid, 1.)
        pt = bridge.project(tea.logp[r, t], bridge.tid, 1.)
        return (ps * (ps.clamp_min(1e-30).log() - pt.clamp_min(1e-30).log())).sum(-1)
    difficulty = torch.stack([x.mean() for x in tea.nll])
    if args.mode in ("onpolicy", "mixed"):
        gold = score(student, batch, memory=sm)
        ce = ce_loss(gold)
        if args.mode == "mixed":
            with torch.no_grad():
                gold_tea = score(teacher, batch, memory=tm)
            gold_kl = bridge.align(gold, gold_tea, args.temperature)[-1].mean()
            kl = kl * args.on_policy_ratio + (1 - args.on_policy_ratio) * gold_kl
        return (1 - args.kd_weight) * ce + args.kd_weight * kl.mean()

    # The policy sees teacher features at matching prefixes. CE also covers
    # student-only boundaries, where the teacher has no next-token distribution.
    ce = pad_sequence(stu.nll, batch_first=True)
    valid = torch.arange(ce.size(1), device=ce.device) < ce.new_tensor(list(map(len, stu.tokens)))[:, None]
    aligned = torch.zeros_like(valid)
    aligned[r, s] = True
    hidden = tea.hidden.new_zeros(*ce.shape, tea.hidden.size(-1))
    hidden[r, s] = tea.hidden[r, t]
    if args.mode == "grpo_encoder":
        # Pool valid acoustic frames to the common decoder boundaries. This
        # supplies encoder context to the policy that weights decoder KL.
        def pool(memory, length):
            states, valid_frames = memory
            out = states.new_zeros(len(states), length, states.size(-1))
            for i, (row, n) in enumerate(zip(states, valid_frames.sum(1))):
                positions = aligned[i].nonzero().flatten()
                pooled = F.adaptive_avg_pool1d(row[:int(n)].T[None], len(positions))
                out[i, positions] = pooled[0].T
            return out

        hidden = pool(tm, ce.size(1))
        stu.hidden = pool(sm, ce.size(1))
    kd = torch.zeros_like(ce)
    kd[r, s] = kl
    return Terms(ce, kd, valid, stu.hidden, hidden, difficulty, additive=args.mode in ("v3", "v3_3"),
                 aligned=aligned)
