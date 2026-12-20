"""Low-rank adapters (LoRA) for freezing a trained ENTIA and adapting a domain.

LoRA wraps every nn.Linear in the model.  At initialization lora_B is zero, so
the wrapped model is *exactly* the base model.  Only lora_A / lora_B receive
gradient; all base weights are frozen.  ``merge_lora_`` folds the adapters back
into the base weights and restores the original model structure / state_dict
names, so existing eval tools can load a merged checkpoint normally.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float | None = None,
                 init_std: float = 0.01):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(rank if alpha is None else alpha) / float(rank)
        for p in base.parameters():
            p.requires_grad_(False)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features,
                                                device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank,
                                                device=dev, dtype=dt))
        nn.init.normal_(self.lora_A, mean=0.0, std=init_std)

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def _replace_linear(parent: nn.Module, rank: int, alpha: float | None):
    n = 0
    for name, child in list(parent.named_children()):
        # nn.MultiheadAttention calls F.linear(out_proj.weight, ...) internally,
        # so a wrapper around out_proj would never run.  Skip attention; adapt
        # the MLP/readout linears (all called through module.forward).
        if isinstance(child, nn.MultiheadAttention):
            continue
        if isinstance(child, nn.Linear):
            setattr(parent, name, LoRALinear(child, rank=rank, alpha=alpha))
            n += 1
        elif not isinstance(child, LoRALinear):
            n += _replace_linear(child, rank, alpha)
    return n


def add_lora(model: nn.Module, rank: int = 16, alpha: float | None = None):
    """Freeze all base params, wrap every nn.Linear with a zero-init LoRA."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = _replace_linear(model, rank, alpha)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return n, trainable, total


def lora_state_dict(model: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if "lora_" in k}


def load_lora_state(model: nn.Module, state: dict):
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError("unexpected LoRA keys: %s" % sorted(unexpected)[:10])
    return missing


def merge_lora_(model: nn.Module):
    """Fold lora_B @ lora_A into base.weight and unwrap LoRALinear modules."""
    def rec(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                with torch.no_grad():
                    child.base.weight.add_((child.lora_B @ child.lora_A) * child.scale)
                setattr(parent, name, child.base)
            else:
                rec(child)
    rec(model)
    return model
