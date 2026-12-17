import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def make_raw_tile(raw: Path, tid: str, rng: np.random.Generator, size: int = 64) -> None:
    """Write one synthetic BRIGHT-like tile (pre RGB, post SAR, label with square buildings)."""
    import tifffile

    label = np.zeros((size, size), np.uint8)
    for _ in range(6):
        y, x = rng.integers(0, size - 10, 2)
        label[y : y + 8, x : x + 8] = rng.integers(1, 4)
    pre = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    post = rng.integers(0, 256, (size, size), dtype=np.uint8)
    post[label == 3] //= 4  # destroyed buildings look darker: something learnable
    for sub, suf, arr in [("pre-event", "_pre_disaster", pre), ("post-event", "_post_disaster", post),
                          ("target", "_building_damage", label)]:
        (raw / sub).mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(raw / sub / f"{tid}{suf}.tif", arr)


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("bright")
    raw, cache, splits = root / "raw", root / "cache", root / "splits"
    splits.mkdir()
    rng = np.random.default_rng(0)
    ids = {"train": [f"turkey-earthquake_{i:08d}" for i in range(6)],
           "val": [f"turkey-earthquake_{i:08d}" for i in range(6, 8)],
           "test": [f"turkey-earthquake_{i:08d}" for i in range(8, 10)]}
    for split, names in ids.items():
        (splits / f"{split}.txt").write_text("\n".join(names) + "\n")
        for tid in names:
            make_raw_tile(raw, tid, rng)
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_cache.py"), "--raw", str(raw),
                    "--cache", str(cache), "--splits", str(splits)], check=True, capture_output=True)
    return {"root": root, "raw": raw, "cache": cache, "splits": splits, "ids": ids}
