"""Training and evaluation loops shared by scripts/train.py and scripts/evaluate.py."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .corruptions import CorruptionAugment, SarScale, apply_corruption
from .data.bright import CLASS_NAMES, BrightTiles, load_sar_stats, num_classes, read_split, worker_init_fn
from .losses import CELovaszLoss, building_loss, cross_modal_loss, gate_supervision_loss
from .metrics import ConfusionMatrix, building_metrics, building_predictions
from .quality_signals import signals as quality_signals
from .models import build_model, count_parameters
from .utils import git_commit, pick_device, seed_everything, write_json


# --------------------------------------------------------------------------- data
def make_dataset(cfg: dict, split: str, train: bool) -> BrightTiles:
    d = cfg["data"]
    ids = read_split(Path(d["splits_dir"]) / f"{split}.txt")
    if d.get("limit"):
        ids = ids[: d["limit"]]
    return BrightTiles(
        cache_dir=d["cache_dir"],
        ids=ids,
        sar_stats=load_sar_stats(sar_stats_path(cfg)),
        task=cfg["task"],
        train=train,
        crop_size=cfg["train"]["crop_size"] if train else None,
        seed=cfg["seed"],
        instances=train and float(cfg["train"].get("building_loss_weight", 0.0)) > 0,
    )


def _collate(items: list[dict]) -> dict:
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k != "id"}
    out["id"] = [it["id"] for it in items]
    return out


def make_loader(ds: BrightTiles, batch_size: int, shuffle: bool, workers: int, seed: int) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, collate_fn=_collate,
        drop_last=shuffle, pin_memory=torch.cuda.is_available(), generator=g,
        worker_init_fn=worker_init_fn if workers > 0 else None, persistent_workers=workers > 0,
    )


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, loader, device, task: str, amp: bool = False, keep_buildings: bool = False,
             corruption: dict | None = None, sar_scale: SarScale | None = None, seed: int = 0) -> dict:
    """Pixel metrics on target pixels + building-level metrics; optional per-building arrays.

    ``corruption`` = {"kind": ..., "severity": ...} applies a deterministic test-time
    corruption (seeded per batch, so every model sees identical corrupted inputs).
    """
    model.eval()
    gate_w = []
    prev_optical = None
    k = num_classes(task)
    cm = ConfusionMatrix(k)
    b_gt, b_pred, b_probs, b_area, b_tile = [], [], [], [], []
    b_wopt, b_sig, b_cy, b_cx = [], [], [], []
    n_tiles, t0 = 0, time.perf_counter()
    for bi, batch in enumerate(loader):
        batch = to_device(batch, device)
        if corruption and corruption["kind"] != "clean":
            other = None
            if corruption["kind"] == "optical_swap":
                if batch["optical"].shape[0] >= 2:
                    other = torch.roll(batch["optical"], 1, dims=0)
                elif prev_optical is not None and prev_optical.shape == batch["optical"].shape:
                    other = prev_optical
                else:  # first single-tile batch: rotated copy stands in for a wrong tile
                    other = torch.rot90(batch["optical"], 2, dims=(-2, -1))
            prev_optical = batch["optical"]
            batch = apply_corruption(batch, corruption["kind"], corruption["severity"], sar_scale,
                                     seed=seed * 100003 + bi, other_optical=other)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(batch)
        if getattr(model, "last_weights", None) is not None:
            gate_w.append(model.last_weights.float().cpu())
        probs = F.softmax(logits.float(), dim=1)
        pred = probs.argmax(1)
        cm.update(pred.cpu().numpy(), batch["target"].cpu().numpy())
        probs_np, label_np = probs.cpu().numpy(), batch["label"].cpu().numpy()
        if keep_buildings:  # per-tile context for abstention reasons and error analysis
            lw = getattr(model, "last_weights", None)
            w_tile = lw[:, 0].float().cpu().numpy() if lw is not None else np.full(probs_np.shape[0], np.nan)
            sig_tile = (quality_signals(batch, sar_scale).float().cpu().numpy() if sar_scale is not None
                        else np.full((probs_np.shape[0], 6), np.nan))
        for i in range(probs_np.shape[0]):
            b = building_predictions(probs_np[i], label_np[i], task)
            b_gt.append(b["gt"]), b_pred.append(b["pred"]), b_probs.append(b["mean_probs"]), b_area.append(b["area"])
            b_tile.extend([batch["id"][i]] * len(b["gt"]))
            if keep_buildings:
                n_b = len(b["gt"])
                b_wopt.append(np.full(n_b, w_tile[i])), b_sig.append(np.repeat(sig_tile[i:i + 1], n_b, 0))
                b_cy.append(b["cy"]), b_cx.append(b["cx"])
        n_tiles += probs_np.shape[0]
    gt, pred = np.concatenate(b_gt), np.concatenate(b_pred)
    out = {
        "pixel": cm.compute(CLASS_NAMES[task]),
        "building": building_metrics(gt, pred),
        "n_tiles": n_tiles,
        "seconds": time.perf_counter() - t0,
    }
    if gate_w:
        w = torch.cat(gate_w)
        out["gate"] = {"w_opt_mean": float(w[:, 0].mean()), "w_sar_mean": float(w[:, 1].mean())}
    if keep_buildings:
        out["_buildings"] = {
            "gt": gt, "pred": pred, "mean_probs": np.concatenate(b_probs),
            "area": np.concatenate(b_area), "tile": np.asarray(b_tile),
            "w_opt": np.concatenate(b_wopt), "signals": np.concatenate(b_sig),
            "cy": np.concatenate(b_cy), "cx": np.concatenate(b_cx),
        }
    model.train()
    return out


# --------------------------------------------------------------------------- train
def _lr_lambda(warmup: int, total: int, min_ratio: float):
    def f(it: int) -> float:
        if it < warmup:
            return (it + 1) / max(warmup, 1)
        p = (it - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    return f


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(cfg: dict, run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    device = pick_device(cfg.get("device", "auto"))
    tc = cfg["train"]
    amp = bool(tc.get("amp", True)) and device.type == "cuda"

    train_ds = make_dataset(cfg, "train", train=True)
    val_ds = make_dataset(cfg, "val", train=False)
    train_dl = make_loader(train_ds, tc["batch_size"], True, tc.get("workers", 2), cfg["seed"])
    val_dl = make_loader(val_ds, cfg["eval"]["batch_size"], False, tc.get("workers", 2), cfg["seed"])

    k = num_classes(cfg["task"])
    model = build_model(cfg["model"], k, sar_stats=train_ds.sar_stats).to(device)
    gate_lambda = float(tc.get("gate_loss_weight", 0.0))
    building_lambda = float(tc.get("building_loss_weight", 0.0))
    xm_lambda = float(tc.get("cross_modal_loss_weight", 0.0))
    xm_margin = float(tc.get("cross_modal_margin", 0.3))
    augment = CorruptionAugment(tc.get("corruptions"), SarScale.from_stats(train_ds.sar_stats), cfg["seed"])
    criterion = CELovaszLoss(tc.get("lovasz_weight", 0.75), class_weights=tc.get("class_weights")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 1e-2))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(tc.get("warmup_iters", 200), tc["iters"], tc.get("min_lr_ratio", 0.01)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    meta = {"config": cfg, "git_commit": git_commit(), "device": str(device),
            "params": count_parameters(model), "n_train": len(train_ds), "n_val": len(val_ds)}
    write_json(run_dir / "run_meta.json", meta)

    it, best, best_it = 0, -1.0, -1
    last = run_dir / "last.pt"
    if last.exists():  # resume after a Kaggle/Colab interruption
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]), scaler.load_state_dict(st["scaler"])
        it, best, best_it = st["iter"], st["best"], st["best_iter"]
        train_ds.rng = np.random.default_rng(cfg["seed"] + it)
        print(f"resumed from iter {it} (best val mIoU {best:.4f} @ {best_it})")

    log = open(run_dir / "log.jsonl", "a")
    model.train()
    t0, running = time.perf_counter(), []
    while it < tc["iters"]:
        for batch in train_dl:
            if it >= tc["iters"]:
                break
            batch = augment(to_device(batch, device))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(batch)
                loss = criterion(logits.float(), batch["target"])
                w = getattr(model, "weights_for_loss", None)
                if building_lambda > 0 and "instance" in batch:
                    loss = loss + building_lambda * building_loss(logits.float(), batch["instance"], batch["target"],
                                                                  criterion.class_weights)
                pair = getattr(model, "cross_modal_pair", None)
                if xm_lambda > 0 and pair is not None:
                    clean = 1 - batch["gate_mask"] if "gate_mask" in batch else None
                    loss = loss + xm_lambda * cross_modal_loss(*pair, batch["target"], clean, xm_margin)
                if gate_lambda > 0 and w is not None and "gate_mask" in batch:
                    loss = loss + gate_lambda * gate_supervision_loss(w.float(), batch["gate_target"], batch["gate_mask"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            it += 1
            running.append(loss.item())

            if it % tc.get("log_every", 50) == 0:
                rec = {"iter": it, "loss": float(np.mean(running)), "lr": sched.get_last_lr()[0],
                       "sec": round(time.perf_counter() - t0, 1)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"), log.flush()
                running = []

            if it % tc.get("eval_every", 500) == 0 or it == tc["iters"]:
                res = evaluate(model, val_dl, device, cfg["task"], amp)
                miou = res["pixel"]["mIoU"]
                rec = {"iter": it, "val_mIoU": miou, "val_building_macro_F1": res["building"]["macro_F1"],
                       "val_IoU": res["pixel"]["IoU"]}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n"), log.flush()
                if miou > best:
                    best, best_it = miou, it
                    _save(run_dir / "best.pt", {"model": model.state_dict(), "iter": it, "val_mIoU": miou})

            if it % tc.get("ckpt_every", 500) == 0 or it == tc["iters"]:
                _save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                             "scaler": scaler.state_dict(), "iter": it, "best": best, "best_iter": best_it})
    log.close()

    summary = {"best_val_mIoU": best, "best_iter": best_it, "iters": it,
               "train_minutes": round((time.perf_counter() - t0) / 60, 2), **meta}
    write_json(run_dir / "train_summary.json", summary)
    return summary


def sar_stats_path(cfg: dict) -> Path:
    d = cfg["data"]
    return Path(d.get("sar_stats") or Path(d["cache_dir"]) / "sar_stats.json")


def load_for_eval(run_dir: str | Path, ckpt: str = "best.pt", device: str = "auto", cache_dir: str | None = None):
    """Rebuild a trained model. ``cache_dir`` points the config at the data on this machine."""
    from .utils import deep_update

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text())
    if "combo" in meta:
        return _load_combo(run_dir, meta["combo"], device, cache_dir)
    cfg = meta["config"]
    if cache_dir:
        cfg = deep_update(cfg, {"data": {"cache_dir": cache_dir, "sar_stats": None}})
    dev = pick_device(device)
    mcfg = dict(cfg["model"])
    mcfg["encoder_weights"] = None  # weights come from the checkpoint
    model = build_model(mcfg, num_classes(cfg["task"]), sar_stats=load_sar_stats(sar_stats_path(cfg))).to(dev)
    st = torch.load(run_dir / ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(st["model"])
    model.eval()
    return model, cfg, dev


def _load_combo(run_dir: Path, combo: dict, device: str, cache_dir: str | None):
    """A test-time combination of trained runs (see ``models/combine.py`` and ``scripts/make_combo.py``).

    Member paths are relative to the combination's parent directory, so a results folder can be moved.
    """
    from .models.combine import FallbackRouter, FlipTTA, ProbEnsemble

    root = run_dir.parent
    members = [load_for_eval(root / m, combo.get("ckpt", "best.pt"), device, cache_dir) for m in combo["members"]]
    cfg, dev = members[0][1], members[0][2]
    model = members[0][0] if len(members) == 1 else ProbEnsemble([m for m, _, _ in members])
    if combo.get("tta"):
        model = FlipTTA(model)
    if combo.get("fallback"):
        fb, _, _ = load_for_eval(root / combo["fallback"], combo.get("ckpt", "best.pt"), device, cache_dir)
        model = FallbackRouter(model, fb, watch=combo.get("watch", "sar"))
    model.eval()
    return model, cfg, dev
