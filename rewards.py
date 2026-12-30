from contextlib import contextmanager
import unicodedata

import torch


def normalize_text(text):
    """Ignore case/punctuation; keep word boundaries for WER."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in text if not unicodedata.category(c).startswith("P")).split())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def transcript_reward(reference, hypothesis, metric="cer"):
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if metric == "wer":
        reference, hypothesis = reference.split(), hypothesis.split()
    else:
        reference, hypothesis = "".join(reference.split()), "".join(hypothesis.split())
    # Do not cap error rates: excessive insertions should continue to be penalized.
    return -edit_distance(reference, hypothesis) / max(len(reference), 1)


def completion_mask(tokens, eos_token_id, pad_token_id):
    """Include the first EOS, even when EOS and PAD share an ID."""
    eos = tokens.eq(eos_token_id)
    mask = (eos.cumsum(dim=1) - eos.long()).eq(0)
    if pad_token_id != eos_token_id:
        mask &= tokens.ne(pad_token_id)
    return mask


def grpo_loss(logps, old_logps, ref_logps, rewards, mask, num_generations,
              beta=0.04, epsilon=0.2, loss_type="grpo", epsilon_high=5.0):
    groups = rewards.reshape(-1, num_generations)
    advantages = ((groups - groups.mean(1, keepdim=True)) /
                  (groups.std(1, keepdim=True, unbiased=False) + 1e-4)).reshape(-1)
    ratio = (logps - old_logps).exp()
    if loss_type == "cispo":
        objective = ratio.clamp(max=epsilon_high).detach() * advantages[:, None] * logps
    else:
        objective = torch.minimum(ratio * advantages[:, None],
                                  ratio.clamp(1 - epsilon, 1 + epsilon) * advantages[:, None])
    kl = torch.zeros_like(logps)
    if ref_logps is not None:
        delta = ref_logps - logps
        kl = delta.exp() - delta - 1
    # Token-level mean over the batch: per-sequence means dilute negative
    # advantages of long (hallucinated) samples and favor longer outputs.
    tokens = mask.sum().clamp_min(1)
    loss = (-objective + beta * kl).masked_fill(~mask, 0).sum() / tokens
    return loss, kl.detach().masked_fill(~mask, 0).sum() / tokens


def reward_objective(logps, rewards, mask, num_generations):
    """On-policy GRPO reward ascent, no reference KL; constant groups give zero."""
    groups = rewards.reshape(-1, num_generations)
    advantages = ((groups - groups.mean(1, keepdim=True)) /
                  (groups.std(1, keepdim=True, unbiased=False) + 1e-4)).flatten().detach()
    ratio = (logps - logps.detach()).exp()
    token_rewards = (ratio * advantages[:, None]).masked_fill(~mask, 0)
    return (token_rewards.sum(1) / mask.sum(1).clamp_min(1)).mean()


def gradients(objective, parameters):
    values = torch.autograd.grad(objective, parameters, allow_unused=True)
    return tuple(torch.zeros_like(p) if g is None else g.detach()
                 for p, g in zip(parameters, values))


def token_alignment_scores(token_losses, parameters, direction):
    """Exact -JVP via two VJPs, without materializing token x parameter Jacobians."""
    probe = torch.zeros_like(token_losses, requires_grad=True)
    vjp = torch.autograd.grad(token_losses, parameters, grad_outputs=probe,
                              create_graph=True, allow_unused=True)
    active = [(g, d.detach()) for g, d in zip(vjp, direction)
              if g is not None and g.requires_grad]
    if not active:
        return torch.zeros_like(token_losses)
    score = torch.autograd.grad(tuple(g for g, _ in active), probe,
                               grad_outputs=tuple(d for _, d in active))[0]
    return -score.detach()


class AdamWLookahead:
    """Read-only AdamW step and its gradient VJP (Eq. 12), including clipping.

    No optimizer.step(), state initialization, .grad writes or scheduler changes.
    The derivative at zero second moment uses the continuous zero-gradient limit
    rather than sqrt(0)'s NaN from naive autograd through AdamW.
    """

    def __init__(self, optimizer, parameters, raw_gradients, max_grad_norm):
        optimizer = getattr(optimizer, "optimizer", optimizer)
        if not isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("RAD lookahead requires torch.optim.AdamW")
        self.raw_gradients = tuple(g.detach() for g in raw_gradients)
        norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(g) for g in self.raw_gradients]))
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite RAD lookahead gradient")
        self.norm = norm
        self.max_grad_norm = max_grad_norm
        self.scale = ((max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
                      if max_grad_norm > 0 else norm.new_tensor(1.0))
        groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
        self.updated, self.diagonals = [], []
        with torch.no_grad():
            for parameter, raw in zip(parameters, self.raw_gradients):
                group = groups[id(parameter)]
                if any(group.get(flag, False) for flag in ("amsgrad", "maximize", "differentiable")):
                    raise ValueError("RAD does not support AMSGrad/maximize/differentiable AdamW")
                state = optimizer.state.get(parameter, {})
                step = int(state.get("step", 0)) + 1
                beta1, beta2 = group["betas"]
                grad = raw * self.scale
                first = state.get("exp_avg", torch.zeros_like(parameter))
                second = state.get("exp_avg_sq", torch.zeros_like(parameter))
                m_hat = (beta1 * first + (1 - beta1) * grad) / (1 - beta1 ** step)
                v_hat = (beta2 * second + (1 - beta2) * grad.square()) / (1 - beta2 ** step)
                root = v_hat.sqrt()
                denom = root + group["eps"]
                lr = group["lr"]
                self.updated.append(parameter.detach() * (1 - lr * group["weight_decay"])
                                    - lr * m_hat / denom)
                a = (1 - beta1) / (1 - beta1 ** step)
                b = (1 - beta2) / (1 - beta2 ** step)
                # d(m_hat / (sqrt(v_hat) + eps)) / d(clipped_gradient).
                correction = torch.where(root > 0,
                    m_hat * b * grad / (root.clamp_min(torch.finfo(root.dtype).tiny) * denom.square()),
                    torch.zeros_like(root))
                self.diagonals.append(lr * (a / denom - correction))

    def reward_direction(self, reward_gradients):
        """p = -(d AdamW / d raw_gradient)^T grad J, without lambda/N."""
        values = tuple(d * r for d, r in zip(self.diagonals, reward_gradients))
        if self.scale < 1:
            dot = sum((g * value).sum() for g, value in zip(self.raw_gradients, values))
            correction = self.max_grad_norm * dot / (self.norm * (self.norm + 1e-6).square())
            return tuple(self.scale * value - g * correction
                         for g, value in zip(self.raw_gradients, values))
        return values


@contextmanager
def temporary_parameters(parameters, values):
    """Always roll back parameters, including when meta generation raises."""
    originals = [p.detach().clone() for p in parameters]
    try:
        with torch.no_grad():
            for parameter, value in zip(parameters, values):
                parameter.copy_(value)
        yield
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
