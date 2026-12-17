"""Reading BRIGHT GeoTIFFs and the per-tile .npz cache."""
from __future__ import annotations

from pathlib import Path

import numpy as np

SUFFIX = {"pre": "_pre_disaster.tif", "post": "_post_disaster.tif", "label": "_building_damage.tif"}
FOLDER = {"pre": "pre-event", "post": "post-event", "label": "target"}


def read_tif(path: str | Path) -> np.ndarray:
    """Return an (H, W) or (H, W, C) array. Tries tifffile, then rasterio, then PIL."""
    path = str(path)
    try:
        import tifffile

        arr = tifffile.imread(path)
        # tifffile returns (C, H, W) for some planar files
        if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[-1] > 4:
            arr = np.moveaxis(arr, 0, -1)
        return arr
    except Exception:
        pass
    try:
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read()
        return arr[0] if arr.shape[0] == 1 else np.moveaxis(arr, 0, -1)
    except Exception:
        pass
    from PIL import Image

    return np.array(Image.open(path))


def raw_paths(raw_dir: str | Path, tile_id: str) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    return {k: raw_dir / FOLDER[k] / f"{tile_id}{SUFFIX[k]}" for k in SUFFIX}


def load_raw_tile(raw_dir: str | Path, tile_id: str) -> dict[str, np.ndarray]:
    """Load one tile as pre (3,H,W) uint8, post (1,H,W) native dtype, label (H,W) uint8."""
    p = raw_paths(raw_dir, tile_id)
    pre = read_tif(p["pre"])
    if pre.ndim == 2:
        pre = np.repeat(pre[..., None], 3, axis=-1)
    pre = np.moveaxis(pre[..., :3], -1, 0)
    post = read_tif(p["post"])
    if post.ndim == 3:
        post = post[..., 0]
    label = read_tif(p["label"])
    if label.ndim == 3:
        label = label[..., 0]
    if pre.dtype != np.uint8:
        pre = np.clip(pre, 0, 255).astype(np.uint8)
    return {"pre": pre, "post": post[None], "label": label.astype(np.uint8)}


def save_cached(cache_dir: str | Path, tile_id: str, tile: dict[str, np.ndarray]) -> Path:
    path = Path(cache_dir) / f"{tile_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **tile)
    return path


def load_cached(cache_dir: str | Path, tile_id: str) -> dict[str, np.ndarray]:
    with np.load(Path(cache_dir) / f"{tile_id}.npz") as z:
        return {k: z[k] for k in z.files}
