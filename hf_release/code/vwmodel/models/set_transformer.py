"""Minimal Set Transformer (MAB / ISAB) with a global token."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class MAB(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, y: torch.Tensor, mask_y=None) -> torch.Tensor:
        q = self.ln1(x)
        k = self.ln1(y)
        key_padding = None if mask_y is None else ~mask_y
        out, _ = self.att(q, k, k, key_padding_mask=key_padding, need_weights=False)
        x = x + out
        x = x + self.ff(self.ln2(x))
        return x


class ISAB(nn.Module):
    """Induced set attention block: O(N*m) instead of O(N^2)."""

    def __init__(self, d: int, heads: int, m: int = 32, dropout: float = 0.0):
        super().__init__()
        self.inducing = nn.Parameter(torch.randn(1, m, d) / math.sqrt(d))
        self.mab1 = MAB(d, heads, dropout)
        self.mab2 = MAB(d, heads, dropout)

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        i = self.inducing.expand(x.shape[0], -1, -1)
        h = self.mab1(i, x, mask)          # inducing <- entities
        out = self.mab2(x, h, None)        # entities <- inducing
        return out
