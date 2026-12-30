"""ASR policy optimization and group-relative KD weight learning."""

import torch
from torch import nn
from torch.distributions import Beta, Categorical, kl_divergence

from canary import Audio, encode, generate
from distillation import ada_weight
from rewards import (AdamWLookahead, gradients, grpo_loss, reward_objective,
                     temporary_parameters, token_alignment_scores, transcript_reward)


def group(batch, count):
    return Audio(batch.signal.repeat_interleave(count, 0), batch.lengths.repeat_interleave(count),
                 [x for x in batch.texts for _ in range(count)],
                 [x for x in batch.languages for _ in range(count)])


def rollout_loss(model, reference, batch, args, reward_only=False):
    model.eval()
    repeated = group(batch, args.num_generations)
    memory = tuple(x.repeat_interleave(args.num_generations, 0) for x in encode(model, batch))
    rollout = generate(model, repeated, memory, args.max_new_tokens, args.generation_temperature)
    logps = rollout.logps(model, memory)
    if reward_only:
        rewards = [float(a == b) for a, b in zip(repeated.texts, rollout.texts)]
        return reward_objective(logps, logps.new_tensor(rewards), rollout.mask, args.num_generations)
    rewards = [transcript_reward(a, b, args.reward_metric) for a, b in zip(repeated.texts, rollout.texts)]
    with torch.no_grad():
        ref = rollout.logps(reference, encode(reference, repeated)) if reference is not None else None
    # One on-policy update. Keep dropout and SpecAugment off for identical sampling/scoring.
    loss, kl = grpo_loss(logps, logps.detach(), ref, logps.new_tensor(rewards), rollout.mask,
                         args.num_generations, args.beta, args.epsilon, args.loss_type, args.epsilon_high)
    print(f"reward={sum(rewards)/len(rewards):.4f} kl={kl.item():.5f}")
    return loss


def rad_loss(model, optimizer, token_loss, batch, meta, args, actor):
    # Match reward gradients to the cross-tokenizer loss at shared boundaries.
    parameters = [p for p in model.parameters() if p.requires_grad]
    model.eval()
    if args.rad_variant == "rad":
        inner = args.rad_coefficient * args.initial_weight * token_loss().mean()
        update = AdamWLookahead(optimizer, parameters, gradients(inner, parameters), args.max_grad_norm)
        with temporary_parameters(parameters, update.updated):
            reward = rollout_loss(model, None, meta, args, reward_only=True)
            direction = update.reward_direction(gradients(reward, parameters))
    else:
        logps = actor.logps(model, encode(model, batch))
        correct = [float(x == y) for x, y in zip(actor.texts, batch.texts)]
        reward = reward_objective(logps, logps.new_tensor(correct), actor.mask, args.num_generations)
        direction = gradients(reward, parameters)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        scores = token_alignment_scores(token_loss(), parameters, direction)
    weights = args.initial_weight + (args.gamma * scores).clamp(-1, 1)
    return args.rad_coefficient * (weights * token_loss()).mean()


def build_policy(args, student, teacher, device):
    if args.mode == "counterfactual":
        return nn.Linear(3, len(args.actions), device=device)
    if args.mode in ("beta", "kappa"):
        layer = nn.Linear(3, 2 if args.mode == "kappa" else 1, device=device)
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)
        return layer
    if args.mode == "v3_3":
        from model import qformer_policy_v3 as module
    elif args.mode == "v3_5":
        from model import qformer_policy_v2 as module
    else:
        from model import qformer_policy as module
    if args.qformer_model:
        return module.DecoderQFormerPolicy.from_pretrained(args.qformer_model).to(device)
    config = module.QFormerPolicyConfig(student.cfg.head.hidden_size, teacher.cfg.head.hidden_size,
                                        args.max_tokens, hidden_size=args.policy_width,
                                        num_layers=args.qformer_layers, num_heads=args.qformer_heads,
                                        ffn_dim=args.qformer_ffn_dim)
    policy = module.DecoderQFormerPolicy(config)
    policy.initialize_output(args.qformer_init_weight, args.sampling_temperature)
    return policy.to(device)


def policy_distribution(policy, terms, args):
    if args.mode in ("counterfactual", "beta", "kappa"):
        features = torch.stack([terms.ce.mean(), terms.kd.mean(), terms.difficulty.mean()]).detach()
        out = policy(features)
        if args.mode == "counterfactual":
            return Categorical(logits=out)
        mean = (out[0] + out.new_tensor(args.prior_mean).logit()).sigmoid().clamp(1e-4, 1 - 1e-4)
        concentration = args.beta_concentration
        if args.mode == "kappa":
            concentration = args.beta_concentration * out[1].clamp(-4., 4.).exp()
        return Beta(mean * concentration, (1 - mean) * concentration)
    mask = terms.mask if terms.aligned is None else terms.aligned
    dist = policy(terms.student.detach().float(), terms.teacher.detach().float(), mask, args.sampling_temperature)
    if args.mode == "v3_5":
        shift = ada_weight(terms.difficulty, args).clamp(.001, .999).logit()
        return type(dist)(dist.loc + shift, dist.scale)
    return dist


def action_weight(dist, action, args):
    if isinstance(dist, Categorical):
        return dist.probs.new_tensor(args.actions)[action]
    return action


def virtual_reward(make_terms, weight, optimizer, reward, max_grad_norm=1.):
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
    grads = torch.autograd.grad(make_terms().loss(weight), params, allow_unused=True)
    active = [(p, g) for p, g in zip(params, grads) if g is not None]
    # Each action starts from the same AdamW moments. No mutation of live state.
    params, grads = zip(*active)
    values = AdamWLookahead(optimizer, params, grads, max_grad_norm).updated
    del grads, active
    with temporary_parameters(params, values):
        return reward()


def learn_weight(policy, reference, optimizer, policy_opt, make_terms, reward, args):
    with torch.no_grad():
        terms = make_terms()
    dist = policy_distribution(policy, terms, args)
    count = args.num_generations
    if isinstance(dist, Categorical):
        actions = torch.arange(len(args.actions), device=terms.ce.device)
    else:
        actions = dist.sample((count,)).clamp(1e-6, 1 - 1e-6)
    old = dist.log_prob(actions).detach()
    weights = action_weight(dist, actions, args)
    rewards = terms.ce.new_tensor([virtual_reward(make_terms, w, optimizer, reward, args.max_grad_norm) for w in weights])
    if args.mode == "v3_4":
        prior = ada_weight(terms.difficulty, args)
        valid = terms.aligned
        means = (weights * valid).sum(2) / valid.sum(1).clamp_min(1)
        deviations = (means - prior.T).abs().mean(1)
        rewards = standardize(rewards) - args.ada_reward_coef * standardize(deviations)
    advantage = standardize(rewards).reshape(-1, *([1] * (old.ndim - 1)))
    mask = terms.mask if terms.aligned is None else terms.aligned
    with torch.no_grad():
        ref = policy_distribution(reference, terms, args)
    updates = args.policy_update_steps if advantage.any() else 0
    for _ in range(updates):
        dist = policy_distribution(policy, terms, args)
        logp = dist.log_prob(actions)
        ratio = (logp - old).exp()
        clipped = ratio.clamp(1 - args.epsilon, 1 + args.epsilon)
        loss = -torch.minimum(ratio * advantage, clipped * advantage)
        loss = loss + args.policy_beta * kl_divergence(dist, ref)
        if args.mean_reg and args.mode in ("beta", "kappa"):
            loss = loss + args.mean_reg * (dist.mean - args.prior_mean).square()
        if args.entropy_coef:
            loss = loss - args.entropy_coef * dist.entropy()
        if isinstance(dist, Categorical):
            # Enumerating discrete actions needs the probability mass of each
            # action in the expectation. Ratios alone assume sampled actions.
            loss = -dist.probs @ advantage + args.policy_beta * kl_divergence(dist, ref)
            loss = loss - args.entropy_coef * dist.entropy()
        if loss.ndim == 3:
            loss = loss[:, mask]
        policy_opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        policy_opt.step()
    with torch.no_grad():
        dist = policy_distribution(policy, terms, args)
        if isinstance(dist, Categorical):
            return dist.probs @ dist.probs.new_tensor(args.actions)
        if args.mode == "v3_5":
            return dist.loc.sigmoid()
        return dist.mean


def standardize(x):
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-6)
