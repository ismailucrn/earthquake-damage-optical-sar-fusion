"""Test-time combinations of trained models (no retraining).

Every wrapper returns log-probabilities, so ``softmax(output)`` gives the combined
probabilities and the wrappers can be passed to ``engine.evaluate`` unchanged.

- ``ProbEnsemble``: mean of the members' softmax outputs (e.g. three seeds).
- ``FlipTTA``: mean over identity, horizontal and vertical flips of every image input.
- ``FallbackRouter``: per tile, use the fallback model when the primary model's key input
  is missing (e.g. SAR missing -> optical-only model), detected with the same missing-input
  flag that feeds the reliability gate.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quality_signals import missing_flag

IMAGE_KEYS = ("optical", "sar", "footprint")
_EPS = 1e-8


def _probs(model: nn.Module, batch: dict) -> torch.Tensor:
    return F.softmax(model(batch).float(), dim=1)


def _weights(model: nn.Module) -> torch.Tensor | None:
    w = getattr(model, "last_weights", None)
    return None if w is None else w.float()


class ProbEnsemble(nn.Module):
    def __init__(self, members: list[nn.Module]):
        super().__init__()
        if not members:
            raise ValueError("need at least one member")
        self.members = nn.ModuleList(members)
        self.last_weights = None

    def forward(self, batch: dict) -> torch.Tensor:
        probs, ws = [], []
        for m in self.members:
            probs.append(_probs(m, batch))
            w = _weights(m)
            if w is not None:
                ws.append(w)
        self.last_weights = torch.stack(ws).mean(0) if ws else None
        return torch.log(torch.stack(probs).mean(0) + _EPS)


def _flip(batch: dict, dims: tuple[int, ...]) -> dict:
    out = dict(batch)
    for k in IMAGE_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = torch.flip(out[k], dims)
    return out


class FlipTTA(nn.Module):
    FLIPS: tuple[tuple[int, ...], ...] = ((), (-1,), (-2,))

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.last_weights = None

    def forward(self, batch: dict) -> torch.Tensor:
        acc, ws = 0.0, []
        for dims in self.FLIPS:
            p = _probs(self.model, _flip(batch, dims) if dims else batch)
            acc = acc + (torch.flip(p, dims) if dims else p)
            w = _weights(self.model)
            if w is not None:
                ws.append(w)
        self.last_weights = torch.stack(ws).mean(0) if ws else None
        return torch.log(acc / len(self.FLIPS) + _EPS)


class FallbackRouter(nn.Module):
    """``primary`` everywhere, except tiles whose ``watch`` input is missing, which go to ``fallback``.

    ``last_weights`` reports the primary's gate weights, with (1, 0) / (0, 1) on routed tiles
    (all trust on the fallback's modality), so gate-weight tables stay meaningful.
    """

    def __init__(self, primary: nn.Module, fallback: nn.Module, watch: str = "sar"):
        super().__init__()
        if watch not in ("sar", "optical"):
            raise ValueError("watch must be 'sar' or 'optical'")
        self.primary, self.fallback, self.watch = primary, fallback, watch
        self.last_weights = None
        self.last_routed = None

    def forward(self, batch: dict) -> torch.Tensor:
        flag = missing_flag(batch[self.watch].float()) > 0.5
        p = _probs(self.primary, batch)
        w = _weights(self.primary)
        if flag.any():
            pf = _probs(self.fallback, batch)
            p = torch.where(flag[:, None, None, None], pf, p)
            if w is not None:
                routed = torch.tensor([1.0, 0.0] if self.watch == "sar" else [0.0, 1.0], device=w.device)
                w = torch.where(flag[:, None], routed.expand_as(w), w)
        self.last_weights = w
        self.last_routed = flag
        return torch.log(p + _EPS)
