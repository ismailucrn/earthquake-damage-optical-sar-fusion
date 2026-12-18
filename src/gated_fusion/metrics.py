"""Pixel- and building-level metrics.

Pixel level: confusion matrix over non-ignored pixels -> per-class IoU / F1,
mIoU, overall accuracy.

Building level: buildings are connected components of each damage class in the
raw label (so two touching buildings with different labels stay separate).
For each building the predicted class is the argmax of the mean class
probability inside its footprint; that mean is also the confidence used for
abstention later.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

IGNORE = 255


class ConfusionMatrix:
    def __init__(self, num_classes: int) -> None:
        self.k = num_classes
        self.mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred = np.asarray(pred).reshape(-1)
        target = np.asarray(target).reshape(-1)
        valid = target != IGNORE
        idx = self.k * target[valid].astype(np.int64) + pred[valid].astype(np.int64)
        self.mat += np.bincount(idx, minlength=self.k**2).reshape(self.k, self.k)

    def compute(self, class_names: list[str] | None = None) -> dict:
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        gt = m.sum(1)
        pr = m.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (gt + pr - tp)
            f1 = 2 * tp / (gt + pr)
        present = gt > 0
        names = class_names or [str(i) for i in range(self.k)]
        return {
            "mIoU": float(np.nanmean(np.where(present, iou, np.nan))) if present.any() else float("nan"),
            "macro_F1": float(np.nanmean(np.where(present, f1, np.nan))) if present.any() else float("nan"),
            "OA": float(tp.sum() / max(m.sum(), 1)),
            "IoU": {n: float(v) for n, v in zip(names, iou)},
            "F1": {n: float(v) for n, v in zip(names, f1)},
            "support": {n: int(v) for n, v in zip(names, gt)},
        }


def building_instances(label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (instance map with 0 = none, gt damage class per instance in 1..3)."""
    inst = np.zeros(label.shape, dtype=np.int32)
    classes = []
    nxt = 0
    for c in (1, 2, 3):
        comp, n = ndimage.label(label == c)
        if n:
            inst[comp > 0] = comp[comp > 0] + nxt
            classes.extend([c] * n)
            nxt += n
    return inst, np.asarray(classes, dtype=np.int64)


def building_predictions(probs: np.ndarray, label: np.ndarray, task: str = "footprint") -> dict:
    """probs (K, H, W) softmax for one tile; label raw (H, W) 0..3.

    Returns per-building arrays: gt and pred in {0 intact, 1 damaged, 2 destroyed},
    conf (max mean prob), mean_probs (N, 3), area (pixels).
    """
    if task == "full":  # drop background, renormalise over damage classes
        probs = probs[1:] / np.clip(probs[1:].sum(0, keepdims=True), 1e-8, None)
    inst, gt_cls = building_instances(label)
    n = len(gt_cls)
    if n == 0:
        z = np.zeros(0)
        return {"gt": z.astype(int), "pred": z.astype(int), "conf": z, "mean_probs": np.zeros((0, 3)), "area": z,
                "cy": z, "cx": z}
    flat = inst.reshape(-1)
    area = np.bincount(flat, minlength=n + 1)[1:]
    sums = np.stack([np.bincount(flat, weights=probs[c].reshape(-1), minlength=n + 1)[1:] for c in range(3)], 1)
    mean_probs = sums / np.maximum(area, 1)[:, None]
    yy, xx = np.indices(label.shape)
    cy = np.bincount(flat, weights=yy.reshape(-1), minlength=n + 1)[1:] / np.maximum(area, 1)
    cx = np.bincount(flat, weights=xx.reshape(-1), minlength=n + 1)[1:] / np.maximum(area, 1)
    return {
        "gt": gt_cls - 1,
        "pred": mean_probs.argmax(1),
        "conf": mean_probs.max(1),
        "mean_probs": mean_probs,
        "area": area,
        "cy": cy,
        "cx": cx,
    }


def building_metrics(gt: np.ndarray, pred: np.ndarray, class_names=("intact", "damaged", "destroyed")) -> dict:
    cm = ConfusionMatrix(3)
    cm.update(pred, gt)
    out = cm.compute(list(class_names))
    out["n_buildings"] = int(len(gt))
    return out
