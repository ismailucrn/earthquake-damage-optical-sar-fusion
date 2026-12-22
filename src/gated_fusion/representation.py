"""Do the two branches learn different representations? Linear CKA between encoder features.

Linear centred kernel alignment (Kornblith et al., ICML 2019) compares two sets of features computed on the
same inputs (here: the same pixel positions). It is 1 for representations that differ only by a rotation and
isotropic scaling and near 0 for unrelated ones, and it works across different feature widths.
"""
from __future__ import annotations

import numpy as np
import torch


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """x (N, D1), y (N, D2) features of the same N samples -> CKA in [0, 1]."""
    x = np.asarray(x, np.float64) - np.mean(x, 0, keepdims=True)
    y = np.asarray(y, np.float64) - np.mean(y, 0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    nx, ny = np.linalg.norm(x.T @ x, "fro"), np.linalg.norm(y.T @ y, "fro")
    return float(hsic / (nx * ny)) if nx > 0 and ny > 0 else float("nan")


@torch.no_grad()
def branch_features(model, batch: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Encoder features of a two-branch model, scales 1..5, SAR features as fused (after projection)."""
    x_opt, x_sar = model._inputs(batch)
    f_opt = model.opt_net.encoder(x_opt)[1:]
    f_sar = [proj(f) for proj, f in zip(model.sar_proj, model.sar_encoder(x_sar)[1:])]
    return f_opt, f_sar


def sample_positions(feats: list[torch.Tensor], footprint: torch.Tensor, n: int, gen: torch.Generator):
    """Sample the same n positions (inside footprints when possible) from each (B, C, h, w) map -> list of (B*n, C)."""
    out = []
    for f in feats:
        b, c, h, w = f.shape
        fp = torch.nn.functional.interpolate(footprint.float(), size=(h, w), mode="nearest").view(b, -1)
        rows = []
        for i in range(b):
            cand = torch.nonzero(fp[i] > 0).flatten()
            if len(cand) < n:
                cand = torch.arange(h * w, device=f.device)
            idx = cand[torch.randint(len(cand), (n,), generator=gen).to(cand.device)]
            rows.append(f[i].reshape(c, -1)[:, idx].T)
        out.append(torch.cat(rows).float().cpu())
    return out
