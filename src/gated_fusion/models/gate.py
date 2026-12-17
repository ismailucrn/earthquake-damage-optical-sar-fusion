"""Reliability gate: quality signals (+ pooled deepest features) -> (w_opt, w_sar).

The last layer starts at zero so training begins from equal weights (0.5, 0.5),
i.e. from the ungated model.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..quality_signals import N_SIGNALS, signals


class ReliabilityGate(nn.Module):
    def __init__(self, feat_dim: int = 512, hidden: int = 64, proj: int = 32, use_features: bool = True) -> None:
        super().__init__()
        self.use_features = use_features
        in_dim = N_SIGNALS
        if use_features:
            self.proj_opt = nn.Linear(feat_dim, proj)
            self.proj_sar = nn.Linear(feat_dim, proj)
            in_dim += 2 * proj
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.last_signals: torch.Tensor | None = None

    def forward(self, batch: dict, feat_opt: torch.Tensor, feat_sar: torch.Tensor, scale) -> torch.Tensor:
        s = signals(batch, scale).to(feat_opt.dtype)
        self.last_signals = s.detach()
        z = [s]
        if self.use_features:
            z += [self.proj_opt(feat_opt.mean((-2, -1))), self.proj_sar(feat_sar.mean((-2, -1)))]
        return torch.softmax(self.mlp(torch.cat(z, 1)), dim=1)
