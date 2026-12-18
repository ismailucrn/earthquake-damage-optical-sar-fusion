"""Synthetic BRIGHT-like tiles for tests and the small runnable example (no real data needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def make_raw_tile(raw: Path, tid: str, rng: np.random.Generator, size: int = 64) -> None:
    """Write one synthetic tile (pre RGB, post SAR, label with square buildings) as GeoTIFFs."""
    import tifffile

    label = np.zeros((size, size), np.uint8)
    for _ in range(max(6, size // 10)):
        y, x = rng.integers(0, size - 10, 2)
        label[y : y + 8, x : x + 8] = rng.integers(1, 4)
    pre = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    post = rng.integers(0, 256, (size, size), dtype=np.uint8)
    post[label == 3] //= 4  # destroyed buildings look darker: something learnable
    for sub, suf, arr in [("pre-event", "_pre_disaster", pre), ("post-event", "_post_disaster", post),
                          ("target", "_building_damage", label)]:
        (Path(raw) / sub).mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(Path(raw) / sub / f"{tid}{suf}.tif", arr)


def make_synthetic_dataset(root: Path, n: tuple[int, int, int] = (6, 2, 2), size: int = 64, seed: int = 0) -> dict:
    """Raw tiles + split lists under ``root``; returns paths and ids."""
    root = Path(root)
    raw, splits = root / "raw", root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids, k = {}, 0
    for split, m in zip(("train", "val", "test"), n):
        ids[split] = [f"turkey-earthquake_{i:08d}" for i in range(k, k + m)]
        k += m
        (splits / f"{split}.txt").write_text("\n".join(ids[split]) + "\n")
        for tid in ids[split]:
            make_raw_tile(raw, tid, rng, size)
    return {"root": root, "raw": raw, "splits": splits, "ids": ids}
