"""Compare one-step KD weights from identical student and AdamW states."""
import json
import math

import torch

from canary import score
from distillation import ce_loss, distil_terms
from reinforcement import virtual_reward
from training import Trainer, batches, evaluate, loader, parse_args, repeat


def main(error_rate=False):
    args = parse_args("probe", None)
    if not args.reward_data or args.world != 1:
        raise ValueError("Probe requires --reward_data and a single process")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = Trainer(args, device)
    model = trainer.student.eval()
    rewards = repeat(loader(args.reward_data, args), device)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    name = "weight_wer.jsonl" if error_rate else "weight_ce.jsonl"
    with (args.output_dir / name).open("w", encoding="utf8") as f:
        for i, batch in enumerate(batches(loader(args.train_data, args), device)):
            if i >= (args.max_steps or 1):
                break
            meta = next(rewards)

            @torch.no_grad()
            def cost():
                if error_rate:
                    return evaluate(model, [meta], args)[0]
                return ce_loss(score(model, meta)).item()

            def terms():
                return distil_terms(model, trainer.teacher, batch, trainer.bridge, args)

            before = cost()
            for weight in args.actions:
                after = virtual_reward(terms, weight, trainer.optimizer, cost)
                if not math.isfinite(after):
                    raise FloatingPointError("Non-finite validation cost")
                row = {"batch": i, "kd_weight": weight, "before": before, "after": after, "delta": after - before}
                print(json.dumps(row), file=f, flush=True)
                print(row)


if __name__ == "__main__":
    main()
