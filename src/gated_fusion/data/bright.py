"""BRIGHT Turkey dataset over the .npz cache written by scripts/prepare_cache.py.

Each item is a dict of tensors:
    optical   (3, H, W) float, ImageNet-normalised pre-event RGB
    sar       (1, H, W) float, post-event SAR normalised with train-set stats
    footprint (1, H, W) float, 1 inside a building (label > 0)
    target    (H, W) long, training target (see ``task``)
    label     (H, W) long, raw BRIGHT label 0..3 (for building-level eval)
    id        str

``task="footprint"`` (default, our setting): footprints are known, the model
classifies damage inside them. target = label - 1 in {0 intact, 1 damaged,
2 destroyed}; background pixels are 255 (ignored).
``task="full"``: BRIGHT's 4-class setting, target = label in {0..3}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import load_cached

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None] * 255
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None] * 255
IGNORE = 255
CLASS_NAMES = {
    "footprint": ["intact", "damaged", "destroyed"],
    "full": ["background", "intact", "damaged", "destroyed"],
}


def read_split(path: str | Path) -> list[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def load_sar_stats(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def normalise_sar(sar: np.ndarray, stats: dict) -> np.ndarray:
    x = sar.astype(np.float32)
    if stats.get("log", False):
        x = np.log1p(np.maximum(x, 0))
    return (x - stats["mean"]) / max(stats["std"], 1e-6)


def make_target(label: np.ndarray, task: str) -> np.ndarray:
    label = label.astype(np.int64)
    if task == "full":
        return label
    if task == "footprint":
        t = label - 1
        t[label == 0] = IGNORE
        return t
    raise ValueError(f"unknown task {task!r}")


def num_classes(task: str) -> int:
    return len(CLASS_NAMES[task])


class BrightTiles(Dataset):
    def __init__(
        self,
        cache_dir: str | Path,
        ids: list[str],
        sar_stats: dict,
        task: str = "footprint",
        train: bool = False,
        crop_size: int | None = 512,
        seed: int = 0,
        instances: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.ids = list(ids)
        self.sar_stats = sar_stats
        self.task = task
        self.train = train
        self.crop_size = crop_size
        self.rng = np.random.default_rng(seed)
        self.instances = instances  # add a per-building instance map (for the building-level loss)

    def __len__(self) -> int:
        return len(self.ids)

    def _augment(self, arrays: list[np.ndarray]) -> list[np.ndarray]:
        """Shared random crop + flips + rot90. Arrays are (C, H, W)."""
        h, w = arrays[0].shape[-2:]
        if self.crop_size and (h > self.crop_size or w > self.crop_size):
            cs = self.crop_size
            y = int(self.rng.integers(0, h - cs + 1))
            x = int(self.rng.integers(0, w - cs + 1))
            arrays = [a[..., y : y + cs, x : x + cs] for a in arrays]
        if self.rng.random() < 0.5:
            arrays = [a[..., ::-1] for a in arrays]
        if self.rng.random() < 0.5:
            arrays = [a[..., ::-1, :] for a in arrays]
        k = int(self.rng.integers(0, 4))
        if k:
            arrays = [np.rot90(a, k, axes=(-2, -1)) for a in arrays]
        return [np.ascontiguousarray(a) for a in arrays]

    def __getitem__(self, i: int) -> dict:
        tid = self.ids[i]
        t = load_cached(self.cache_dir, tid)
        pre, post, label = t["pre"], t["post"], t["label"][None]
        if self.train:
            pre, post, label = self._augment([pre, post, label])
        out = tile_tensors(pre, post, label[0], self.sar_stats, self.task, tid)
        if self.instances:
            from ..metrics import building_instances

            out["instance"] = torch.from_numpy(building_instances(label[0])[0].astype(np.int64))
        return out


def tile_tensors(pre: np.ndarray, post: np.ndarray, label: np.ndarray, sar_stats: dict,
                 task: str = "footprint", tid: str = "") -> dict:
    """Raw cached arrays (pre (3,H,W) uint8, post (1,H,W) uint8, label (H,W)) -> model inputs."""
    optical = (pre.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
    sar = normalise_sar(post, sar_stats)
    return {
        "optical": torch.from_numpy(np.ascontiguousarray(optical)),
        "sar": torch.from_numpy(np.ascontiguousarray(sar.astype(np.float32))),
        "footprint": torch.from_numpy((label > 0).astype(np.float32)[None]),
        "target": torch.from_numpy(make_target(label, task)),
        "label": torch.from_numpy(label.astype(np.int64)),
        "id": tid,
    }


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker its own augmentation stream."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    base = int(torch.initial_seed()) % (2**32)
    ds.rng = np.random.default_rng(base + worker_id)
