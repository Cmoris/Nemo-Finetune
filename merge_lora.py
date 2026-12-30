"""Re-export a trained Canary adapter checkpoint as a standalone .nemo file."""
import argparse
from pathlib import Path

import torch

from adapters import enable_lora
from canary import STUDENT, load_model, save_student


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--base_model", default=STUDENT)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=float, default=16.)
    p.add_argument("--freeze_encoder", action="store_true")
    args = p.parse_args()
    if args.output.exists() or args.output.suffix != ".nemo":
        p.error("--output must be a new .nemo file")
    model = load_model(args.base_model, "cpu")
    enable_lora(model, args.lora_rank, args.lora_alpha, args.freeze_encoder)
    state = torch.load(args.checkpoint / "state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["student"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_student(model, args.base_model, args.output)


if __name__ == "__main__":
    main()
