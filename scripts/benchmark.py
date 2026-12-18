"""Quality-cost measurement (I13): parameters, latency per tile, peak memory, gate overhead.

    python scripts/benchmark.py --configs baseline sar_only two_branch gated_v2 --size 1024 --out results/benchmark_t4.json

Random weights are enough for timing. On CUDA, peak memory is reported; on MPS/CPU only latency.
Gate overhead = time of the quality signals + gate MLP, as a share of the full forward pass.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import _path  # noqa: F401
from gated_fusion.corruptions import SarScale
from gated_fusion.models import build_model, count_parameters
from gated_fusion.utils import load_config, pick_device, write_json

STATS = {"mean": 46.4, "std": 39.1, "log": False}


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def timed(fn, dev, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / reps * 1000


@torch.no_grad()
def bench(name: str, dev, size: int, warmup: int, reps: int, amp: bool) -> dict:
    cfg = load_config(Path("configs") / f"{name}.yaml")
    mcfg = {**cfg["model"], "encoder_weights": None}
    model = build_model(mcfg, 3, sar_stats=STATS).to(dev).eval()
    batch = {"optical": torch.randn(1, 3, size, size, device=dev), "sar": torch.randn(1, 1, size, size, device=dev),
             "footprint": (torch.rand(1, 1, size, size, device=dev) > 0.7).float()}
    use_amp = amp and dev.type == "cuda"

    def fwd():
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
            model(batch)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ms = timed(fwd, dev, warmup, reps)
    out = {"model": name, "params_M": count_parameters(model) / 1e6, "ms_per_tile": ms, "size": size,
           "device": str(dev), "amp": use_amp}
    if dev.type == "cuda":
        out["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2**20
    gate = getattr(model, "gate", None)
    if gate is not None:
        scale = SarScale.from_stats(STATS)
        f = model.opt_net.encoder.out_channels[-1]
        deep = torch.randn(1, f, size // 32, size // 32, device=dev)
        g_ms = timed(lambda: gate(batch, deep, deep, scale), dev, warmup, reps)
        out["gate_ms"] = g_ms
        out["gate_share"] = g_ms / ms
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["baseline", "sar_only", "optical_only", "two_branch", "gated_v2"])
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    dev = pick_device(args.device)
    rows = [bench(n, dev, args.size, args.warmup, args.reps, not args.no_amp) for n in args.configs]
    for r in rows:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
    if args.out:
        write_json(args.out, rows)


if __name__ == "__main__":
    main()
