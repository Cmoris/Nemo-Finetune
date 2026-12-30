"""Low rank updates to Canary attention projections, merged on .nemo export."""
import math
from contextlib import contextmanager

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))

    @torch.no_grad()
    def merged(self):
        return self.base.weight + self.scale * (self.up.weight @ self.down.weight)


def enable_lora(model, rank, alpha, freeze_encoder):
    model.requires_grad_(False)
    targets = {"linear_q", "linear_v", "query_net", "value_net", "q_proj", "v_proj"}
    found = []
    for name, layer in list(model.named_modules()):
        if freeze_encoder and name.startswith("encoder."):
            continue
        if isinstance(layer, nn.Linear) and name.split(".")[-1] in targets:
            model.set_submodule(name, LoRALinear(layer, rank, alpha))
            found.append(name)
    if not found:
        raise ValueError("Canary attention projections missing")
    print(f"LoRA rank={rank}, projections={len(found)}")


@contextmanager
def merged_weights(model):
    """Export ordinary NeMo parameter names without modifying optimizer state."""
    def merge(module, state, prefix, metadata):
        for name, layer in module.named_modules():
            if isinstance(layer, LoRALinear):
                key = prefix + name + "."
                state[key + "weight"] = layer.merged()
                if layer.base.bias is not None:
                    state[key + "bias"] = layer.base.bias.detach()
                for suffix in layer.state_dict():
                    state.pop(key + suffix)

    handle = model.register_state_dict_post_hook(merge)
    try:
        yield
    finally:
        handle.remove()
