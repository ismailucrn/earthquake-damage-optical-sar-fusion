"""Model registry. Every model takes the batch dict and returns logits (B, K, H, W)."""
from __future__ import annotations

import torch.nn as nn

from .early_fusion import EarlyFusionUNet

MODELS = {"early_fusion": EarlyFusionUNet}


def build_model(model_cfg: dict, num_classes: int) -> nn.Module:
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; have {sorted(MODELS)}")
    return MODELS[name](num_classes=num_classes, **cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
