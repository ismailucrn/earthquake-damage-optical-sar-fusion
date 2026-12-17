"""Input corruptions for training augmentation and the test-time corruption grid.

All functions work on a batch dict of *normalised* tensors (as produced by
BrightTiles) and return a new dict; they never touch ``footprint``, ``target``
or ``label`` because those live in the optical (pre-event) geometry.

Real-world counterparts:
    sar_shift       co-registration error between SAR and optical
    sar_speckle     fewer looks / weaker SAR signal (multiplicative gamma noise)
    optical_missing no pre-event archive image
    optical_swap    wrong geo-match: optical from another tile (conflicting input)
    sar_missing     no satellite pass yet (no damage evidence at all)
    optical_cloud   clouds / haze in the archive image
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .data.bright import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class SarScale:
    """Maps normalised SAR back to the non-negative intensity scale and forward again."""

    mean: float
    std: float
    log: bool = False

    @classmethod
    def from_stats(cls, stats: dict) -> "SarScale":
        return cls(stats["mean"], stats["std"], bool(stats.get("log", False)))

    def to_raw(self, x: torch.Tensor) -> torch.Tensor:
        v = x * self.std + self.mean
        return torch.expm1(v).clamp_min(0) if self.log else v.clamp_min(0)

    def to_norm(self, raw: torch.Tensor) -> torch.Tensor:
        v = torch.log1p(raw) if self.log else raw
        return (v - self.mean) / self.std


def _gen(seed: int | None, device) -> torch.Generator | None:
    if seed is None:
        return None
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def _rand(shape, g) -> torch.Tensor:
    return torch.rand(shape, generator=g)


def shift_image(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate (B, C, H, W) by (dy, dx) pixels, filling the gap with 0 (= mean after normalisation)."""
    if dy == 0 and dx == 0:
        return x
    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[..., yd, xd] = x[..., ys, xs]
    return out


# --------------------------------------------------------------------------- single corruptions
def sar_shift(batch: dict, pixels: float, seed: int | None = None) -> dict:
    """Shift each sample's SAR by ``pixels`` in a random direction."""
    if pixels <= 0:
        return batch
    g = _gen(seed, batch["sar"].device)
    sar = batch["sar"].clone()
    for i in range(sar.shape[0]):
        ang = float(_rand(1, g)) * 2 * math.pi
        dy, dx = round(pixels * math.sin(ang)), round(pixels * math.cos(ang))
        sar[i : i + 1] = shift_image(sar[i : i + 1], dy, dx)
    return {**batch, "sar": sar}


def sar_speckle(batch: dict, looks: float, scale: SarScale, seed: int | None = None) -> dict:
    """Multiply SAR intensity by Gamma(L, 1/L) noise (mean 1). Smaller L = stronger speckle."""
    if looks is None or looks <= 0 or math.isinf(looks):
        return batch
    g = _gen(seed, batch["sar"].device)
    raw = scale.to_raw(batch["sar"])
    if g is None:
        noise = torch.distributions.Gamma(looks, looks).sample(raw.shape)
    else:  # Gamma via Marsaglia-Tsang is not seedable per call; use sum-of-exponentials for integer L
        k = max(int(round(looks)), 1)
        u = _rand((k, *raw.shape), g).clamp_min(1e-12)
        noise = (-torch.log(u)).sum(0) / k
    return {**batch, "sar": scale.to_norm(raw * noise.to(raw.device))}


def optical_missing(batch: dict, **_) -> dict:
    return {**batch, "optical": torch.zeros_like(batch["optical"])}


def sar_missing(batch: dict, **_) -> dict:
    return {**batch, "sar": torch.zeros_like(batch["sar"])}


def optical_swap(batch: dict, other_optical: torch.Tensor | None = None, **_) -> dict:
    """Replace optical with another tile's (given, or rolled within the batch)."""
    if other_optical is None:
        if batch["optical"].shape[0] < 2:
            return batch
        other_optical = torch.roll(batch["optical"], 1, dims=0)
    return {**batch, "optical": other_optical.to(batch["optical"].device)}


def optical_cloud(batch: dict, fraction: float, seed: int | None = None) -> dict:
    """Paint white rectangles until roughly ``fraction`` of the tile is covered."""
    if fraction <= 0:
        return batch
    g = _gen(seed, batch["optical"].device)
    opt = batch["optical"].clone()
    b, _, h, w = opt.shape
    white = torch.from_numpy((255 - IMAGENET_MEAN) / IMAGENET_STD).to(opt)
    for i in range(b):
        mask = torch.zeros(h, w, dtype=torch.bool)
        for _ in range(200):
            if mask.float().mean() >= fraction:
                break
            ph = int(h * (0.1 + 0.25 * float(_rand(1, g))))
            pw = int(w * (0.1 + 0.25 * float(_rand(1, g))))
            y = int(float(_rand(1, g)) * (h - ph))
            x = int(float(_rand(1, g)) * (w - pw))
            mask[y : y + ph, x : x + pw] = True
        opt[i][:, mask.to(opt.device)] = white.expand(-1, h, w)[:, mask.to(opt.device)]
    return {**batch, "optical": opt}


# --------------------------------------------------------------------------- test grid
def corruption_grid() -> list[dict]:
    """The fixed test-time grid (CLAUDE.md section 4). Each entry: name, kind, severity."""
    grid = [{"name": "clean", "kind": "clean", "severity": 0}]
    grid += [{"name": f"sar_shift_{p}", "kind": "sar_shift", "severity": p} for p in (2, 4, 8, 16)]
    grid += [{"name": f"sar_speckle_L{l}", "kind": "sar_speckle", "severity": l} for l in (8, 4, 2, 1)]
    grid += [{"name": "optical_missing", "kind": "optical_missing", "severity": 1},
             {"name": "optical_swap", "kind": "optical_swap", "severity": 1},
             {"name": "sar_missing", "kind": "sar_missing", "severity": 1}]
    grid += [{"name": f"optical_cloud_{int(f * 100)}", "kind": "optical_cloud", "severity": f} for f in (0.1, 0.3, 0.5)]
    return grid


def apply_corruption(batch: dict, kind: str, severity: float, scale: SarScale, seed: int | None = None,
                     other_optical: torch.Tensor | None = None) -> dict:
    if kind == "clean":
        return batch
    if kind == "sar_shift":
        return sar_shift(batch, severity, seed)
    if kind == "sar_speckle":
        return sar_speckle(batch, severity, scale, seed)
    if kind == "optical_missing":
        return optical_missing(batch)
    if kind == "sar_missing":
        return sar_missing(batch)
    if kind == "optical_swap":
        return optical_swap(batch, other_optical)
    if kind == "optical_cloud":
        return optical_cloud(batch, severity, seed)
    raise ValueError(f"unknown corruption {kind!r}")


# --------------------------------------------------------------------------- training augmentation
class CorruptionAugment:
    """Randomly corrupts training batches, sample by sample.

    cfg example (probabilities per sample):
        {"sar_shift": {"p": 0.3, "max_px": 16}, "sar_speckle": {"p": 0.3, "looks": [1, 8]},
         "optical_missing": {"p": 0.1}, "sar_missing": {"p": 0.05}, "optical_swap": {"p": 0.1},
         "optical_cloud": {"p": 0.1, "max_fraction": 0.5}}
    The same object (same cfg) is used for the gated and the ungated model so the
    ablation can separate the gate's gain from the augmentation's gain.
    """

    def __init__(self, cfg: dict | None, scale: SarScale, seed: int = 0) -> None:
        self.cfg = cfg or {}
        self.scale = scale
        self.g = torch.Generator().manual_seed(seed)

    def _p(self, name: str) -> float:
        return float(self.cfg.get(name, {}).get("p", 0.0))

    def __call__(self, batch: dict) -> dict:
        if not self.cfg:
            return batch
        b = batch["sar"].shape[0]
        opt, sar = batch["optical"].clone(), batch["sar"].clone()
        rolled = torch.roll(batch["optical"], 1, dims=0) if b > 1 else None
        for i in range(b):
            one = {"optical": opt[i : i + 1], "sar": sar[i : i + 1]}
            seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self.g))
            r = torch.rand(6, generator=self.g)
            c = self.cfg
            if r[0] < self._p("sar_shift"):
                px = float(torch.rand(1, generator=self.g)) * c["sar_shift"].get("max_px", 16)
                one = sar_shift(one, px, seed)
            if r[1] < self._p("sar_speckle"):
                lo, hi = c["sar_speckle"].get("looks", [1, 8])
                looks = int(torch.randint(int(lo), int(hi) + 1, (1,), generator=self.g))
                one = sar_speckle(one, looks, self.scale, seed + 1)
            if r[2] < self._p("optical_swap") and rolled is not None:
                one = optical_swap(one, rolled[i : i + 1])
            if r[3] < self._p("optical_cloud"):
                frac = float(torch.rand(1, generator=self.g)) * c["optical_cloud"].get("max_fraction", 0.5)
                one = optical_cloud(one, frac, seed + 2)
            # missing modalities last, never both at once
            if r[4] < self._p("optical_missing"):
                one = optical_missing(one)
            elif r[5] < self._p("sar_missing"):
                one = sar_missing(one)
            opt[i : i + 1], sar[i : i + 1] = one["optical"], one["sar"]
        return {**batch, "optical": opt, "sar": sar}
