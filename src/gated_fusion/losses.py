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


def building_loss(logits: torch.Tensor, instances: torch.Tensor, target: torch.Tensor,
                  class_weights: torch.Tensor | None = None, ignore_index: int = 255) -> torch.Tensor:
    """Cross-entropy on footprint-averaged probabilities, one term per building.

    The evaluation (and the coordinator) decides per building from the mean probability inside its footprint,
    so this loss trains that quantity directly. ``instances`` (B, H, W): 0 = no building, 1..n per tile;
    ``target`` (B, H, W): class per pixel (constant inside a building), ``ignore_index`` outside.
    """
    b, k = logits.shape[:2]
    probs = F.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).reshape(b, -1, k)
    inst = instances.reshape(b, -1).long()
    tgt = target.reshape(b, -1).long()
    offsets = torch.cumsum(torch.cat([inst.new_zeros(1), inst.amax(1)[:-1]]), 0)
    gid = (inst + offsets[:, None])[inst > 0] - 1
    if gid.numel() == 0:
        return logits.sum() * 0.0
    n = int(gid.max()) + 1
    p = probs[inst > 0]
    sums = probs.new_zeros(n, k).index_add_(0, gid, p)
    area = torch.bincount(gid, minlength=n).float()
    cls = tgt.new_full((n,), ignore_index).scatter_(0, gid, tgt[inst > 0])
    keep = (area > 0) & (cls != ignore_index)
    if not keep.any():
        return logits.sum() * 0.0
    mean = sums[keep] / area[keep, None]
    return F.nll_loss(torch.log(mean.clamp_min(1e-8)), cls[keep], weight=class_weights)


def cross_modal_loss(z_opt: torch.Tensor, z_sar: torch.Tensor, target: torch.Tensor,
                     sample_mask: torch.Tensor | None = None, margin: float = 0.3,
                     ignore_index: int = 255) -> torch.Tensor:
    """Label-aware cross-modal alignment of optical and SAR embeddings (B, D, h, w).

    In the spirit of DeCUR (Wang et al., ECCV 2024), only a *common* embedding of each modality is aligned:
    inside intact footprints the pre-event optical and post-event SAR embeddings should agree (1 - cos);
    inside damaged or destroyed footprints the post-event evidence has changed, so their cosine is pushed
    below ``margin``. Aligning everywhere would teach the SAR branch to ignore damage. The two terms are
    averaged separately (damage pixels are rare). ``sample_mask`` (B,) selects samples whose inputs were not
    corrupted (a shifted or missing SAR tile must not be aligned with its optical tile).
    """
    t = F.interpolate(target[:, None].float(), size=z_opt.shape[-2:], mode="nearest")[:, 0].long()
    if sample_mask is not None:
        t = torch.where(sample_mask.view(-1, 1, 1) > 0, t, torch.full_like(t, ignore_index))
    cos = F.cosine_similarity(z_opt.float(), z_sar.float(), dim=1)
    intact, damage = t == 0, (t == 1) | (t == 2)
    loss = cos.sum() * 0.0
    if intact.any():
        loss = loss + (1 - cos[intact]).mean()
    if damage.any():
        loss = loss + F.relu(cos[damage] - margin).mean()
    return loss
