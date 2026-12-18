"""Cross-entropy + Lovász-softmax, the loss BRIGHT uses for its UNet baseline.

Lovász-softmax follows Berman et al., CVPR 2018 (MIT licence reference code).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(probs: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """probs (B, K, H, W) softmax output; target (B, H, W). Mean over classes present."""
    k = probs.shape[1]
    p = probs.permute(0, 2, 3, 1).reshape(-1, k)
    t = target.reshape(-1)
    valid = t != ignore_index
    p, t = p[valid], t[valid]
    if t.numel() == 0:
        return probs.sum() * 0.0
    losses = []
    for c in range(k):
        fg = (t == c).float()
        if fg.sum() == 0:
            continue
        errors = (fg - p[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


class CELovaszLoss(nn.Module):
    def __init__(self, lovasz_weight: float = 0.75, ignore_index: int = 255,
                 class_weights: list[float] | None = None) -> None:
        super().__init__()
        self.lovasz_weight = lovasz_weight
        self.ignore_index = ignore_index
        self.register_buffer("class_weights",
                             torch.tensor(class_weights, dtype=torch.float32) if class_weights else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if (target != self.ignore_index).sum() == 0:
            return logits.sum() * 0.0
        ce = F.cross_entropy(logits, target, weight=self.class_weights, ignore_index=self.ignore_index)
        lov = lovasz_softmax(F.softmax(logits.float(), dim=1), target, self.ignore_index)
        return ce + self.lovasz_weight * lov


def gate_supervision_loss(weights: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Soft cross-entropy between gate weights (B, 2) and reliability targets, on masked samples only."""
    if mask.sum() == 0:
        return weights.sum() * 0.0
    ce = -(target * torch.log(weights.clamp_min(1e-6))).sum(1)
    return (ce * mask).sum() / mask.sum()
