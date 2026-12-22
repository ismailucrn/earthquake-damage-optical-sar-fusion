"""SAR-specific input channels for the SAR branch, computed inside the model from the amplitude image.

Optical images are handled as colour images (RGB, ImageNet statistics). SAR is a coherent measurement whose
noise (speckle) is *multiplicative*: the local standard deviation grows with the local mean. The standard SAR
tools are therefore ratio-based rather than difference-based. Given the amplitude ``A`` (back on its stored
0-255 scale), we compute per pixel, over a ``window`` x ``window`` neighbourhood:

    amp      the normalised amplitude (the only SAR channel of the other models)
    log_amp  log(1 + A): turns multiplicative speckle into additive noise
    lee      Lee-filtered amplitude (Lee 1980), in log scale: speckle-reduced backscatter, using a noise
             coefficient of variation estimated per tile from its most homogeneous windows
    cv       local coefficient of variation std/mean: texture / heterogeneity (rubble is rough)
    roa      ratio-of-averages edge strength (Touzi et al. 1988): 1 - min ratio of the means of opposite
             half-windows, a constant-false-alarm edge detector for multiplicative noise

All channels are computed from the (possibly corrupted) SAR input, so every corruption of the test grid
reaches them, and the module has no learned parameters except a BatchNorm without affine transform that
standardises the channels with training-set statistics.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = ("amp", "log_amp", "lee", "cv", "roa")


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, stride=1)


def _shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """out[..., i, j] = x[..., i + dy, j + dx], with replicated borders."""
    p = max(abs(dy), abs(dx))
    xp = F.pad(x, (p, p, p, p), mode="replicate")
    h, w = x.shape[-2:]
    return xp[..., p + dy:p + dy + h, p + dx:p + dx + w]


def sar_feature_maps(raw: torch.Tensor, window: int = 7, eps: float = 1.0, noise_quantile: float = 0.1) -> torch.Tensor:
    """raw amplitude (B, 1, H, W) >= 0 -> (B, 4, H, W): log_amp, lee (log), cv, roa."""
    raw = raw.float().clamp_min(0)
    m = _box(raw, window)
    var = (_box(raw * raw, window) - m * m).clamp_min(0)
    cv = (var.sqrt() / (m + eps)).clamp(0, 3)
    # noise CV per tile from its most homogeneous (lowest-CV) bright-enough windows
    b = raw.shape[0]
    flat_cv, flat_m = cv.flatten(1), m.flatten(1)
    cv_n = torch.stack([
        torch.quantile(c[mm > 5][:: max(1, int((mm > 5).sum()) // 50000)], noise_quantile)
        if (mm > 5).sum() > 10 else c.new_tensor(0.0)
        for c, mm in zip(flat_cv, flat_m)]).view(b, 1, 1, 1)
    var_x = ((var - (cv_n * m) ** 2) / (1 + cv_n ** 2)).clamp_min(0)
    k = var_x / (var + 1e-6)
    lee = m + k * (raw - m)
    h = window // 2 + 1
    left, right = _shift(m, 0, -h), _shift(m, 0, h)
    up, down = _shift(m, -h, 0), _shift(m, h, 0)
    r_h = torch.minimum((left + eps) / (right + eps), (right + eps) / (left + eps))
    r_v = torch.minimum((up + eps) / (down + eps), (down + eps) / (up + eps))
    roa = 1 - torch.minimum(r_h, r_v)
    return torch.cat([torch.log1p(raw), torch.log1p(lee.clamp_min(0)), cv, roa], 1)


class SarFeatures(nn.Module):
    """Normalised SAR (B, 1, H, W) -> (B, 5, H, W) SAR-specific channels, standardised."""

    def __init__(self, scale, window: int = 7) -> None:
        super().__init__()
        self.scale, self.window = scale, window
        self.norm = nn.BatchNorm2d(len(CHANNELS) - 1, affine=False, momentum=0.01)

    def forward(self, sar: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            maps = sar_feature_maps(self.scale.to_raw(sar.float()), self.window)
        return torch.cat([sar, self.norm(maps).to(sar.dtype)], 1)
