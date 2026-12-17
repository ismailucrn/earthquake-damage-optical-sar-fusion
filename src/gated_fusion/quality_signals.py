"""Cheap per-tile reliability signals that feed the gate.

signals(batch) -> (B, 6) tensor:
    0 ncc_zero     edge-map normalised cross-correlation at zero shift (drops when SAR is shifted)
    1 ncc_peak     best NCC over shifts up to ``max_shift`` px
    2 shift_mag    offset of that best NCC, in units of ``max_shift`` (0 = aligned)
    3 log_enl      log equivalent number of looks of SAR in homogeneous windows (drops with speckle)
    4 opt_missing  1 if the optical tile is constant (missing)
    5 sar_missing  1 if the SAR tile is constant (missing)

Computed without gradients from the normalised inputs; ``SarScale`` maps SAR
back to intensity for the ENL estimate.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .corruptions import SarScale

N_SIGNALS = 6
_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


def _edges(x: torch.Tensor) -> torch.Tensor:
    """x (B, 1, H, W) -> Sobel gradient magnitude (B, 1, H, W)."""
    kx = _SOBEL_X.to(x)[None, None]
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx**2 + gy**2 + 1e-12)


def _standardise(x: torch.Tensor) -> torch.Tensor:
    m = x.mean(dim=(-2, -1), keepdim=True)
    s = x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return (x - m) / s


def alignment(optical: torch.Tensor, sar: torch.Tensor, max_shift: int = 16, work_size: int = 128):
    """Edge NCC between optical (B,3,H,W) and SAR (B,1,H,W). Returns ncc_zero, ncc_peak, shift_mag."""
    h = optical.shape[-1]
    factor = max(h // work_size, 1)
    gray = optical.mean(1, keepdim=True)
    a = F.avg_pool2d(_edges(gray), factor) if factor > 1 else _edges(gray)
    b = F.avg_pool2d(_edges(sar), factor) if factor > 1 else _edges(sar)
    a, b = _standardise(a)[:, 0], _standardise(b)[:, 0]
    n = a.shape[-1] * a.shape[-2]
    corr = torch.fft.ifft2(torch.fft.fft2(a) * torch.conj(torch.fft.fft2(b))).real / n  # circular
    r = max(int(round(max_shift / factor)), 1)
    idx = torch.cat([torch.arange(0, r + 1), torch.arange(-r, 0)]) % a.shape[-1]
    win = corr[:, idx][:, :, idx]  # (B, 2r+1, 2r+1) shifts -r..r (wrapped order)
    flat = win.flatten(1)
    peak, arg = flat.max(1)
    offs = torch.cat([torch.arange(0, r + 1), torch.arange(-r, 0)]).to(a.device).float()
    dy, dx = offs[arg // win.shape[-1]], offs[arg % win.shape[-1]]
    shift_mag = torch.sqrt(dy**2 + dx**2) * factor / max_shift
    return corr[:, 0, 0], peak, shift_mag


def log_enl(sar_raw: torch.Tensor, window: int = 8, quantile: float = 0.75) -> torch.Tensor:
    """log ENL = log(mean^2/var) over windows; the upper quantile picks homogeneous areas."""
    m = F.avg_pool2d(sar_raw, window)
    m2 = F.avg_pool2d(sar_raw**2, window)
    var = (m2 - m**2).clamp_min(1e-8)
    enl = (m**2 / var).flatten(1)
    valid = m.flatten(1) > 1e-6
    enl = torch.where(valid, enl, torch.zeros_like(enl))
    q = torch.quantile(enl, quantile, dim=1)
    return torch.log(q.clamp_min(1e-3))


def missing_flag(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return (x.flatten(1).std(1) < eps).float()


@torch.no_grad()
def signals(batch: dict, scale: SarScale, max_shift: int = 16) -> torch.Tensor:
    opt, sar = batch["optical"].float(), batch["sar"].float()
    ncc0, peak, shift = alignment(opt, sar, max_shift)
    enl = log_enl(scale.to_raw(sar))
    om, sm = missing_flag(opt), missing_flag(sar)
    # alignment is meaningless when either side is missing
    has_both = (1 - om) * (1 - sm)
    return torch.stack([ncc0 * has_both, peak * has_both, shift * has_both, enl * (1 - sm), om, sm], dim=1)
