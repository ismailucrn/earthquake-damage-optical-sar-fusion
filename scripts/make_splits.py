"""Write the Turkey-only train/val/test lists from BRIGHT's standard_ML split.

The lists in data/splits/ are committed; run this only to regenerate them.
Source: github.com/ChenHongruixuan/BRIGHT (Apache-2.0), pinned commit below.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BRIGHT_COMMIT = "59269142f3a3550320513e362692732f46486985"
URL = ("https://raw.githubusercontent.com/ChenHongruixuan/BRIGHT/{commit}/"
       "bda_benchmark/dataset/splitname/standard_ML/{split}_set.txt")
PREFIX = "turkey-earthquake_"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--prefix", default=PREFIX)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with urllib.request.urlopen(URL.format(commit=BRIGHT_COMMIT, split=split)) as r:
            names = [ln.strip() for ln in r.read().decode().splitlines()]
        keep = [n for n in names if n.startswith(args.prefix)]
        (out / f"{split}.txt").write_text("\n".join(keep) + "\n")
        print(f"{split}: {len(keep)} of {len(names)} tiles")


if __name__ == "__main__":
    main()
