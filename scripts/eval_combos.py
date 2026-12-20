"""Define and evaluate test-time combinations of trained runs (no training).

    python scripts/eval_combos.py --results results --cache /path/cache \\
        --combo gated_ens=final_gated_s0,final_gated_s1,final_gated_s2 \\
        --combo gated_fb=final_gated_s0:fallback=final_optical_only_s0 \\
        --combo gated_tta=final_gated_s0:tta

Each combo becomes results/final_<name>_s0 (scripts/make_combo.py), then gets the corruption grid on
val and test, the selective analysis (T fitted on clean val) and, with --error-analysis, error_analysis.py
on test. A combo whose members are missing is skipped with a message.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse(spec: str) -> tuple[str, list[str]]:
    """'name=m1,m2:tta:fallback=r' -> (name, make_combo.py arguments)."""
    name, _, rest = spec.partition("=")
    if not name or not rest:
        raise ValueError(f"bad combo spec {spec!r}")
    parts = rest.split(":")
    args = ["--members", *parts[0].split(",")]
    for opt in parts[1:]:
        key, _, val = opt.partition("=")
        if key == "tta":
            args.append("--tta")
        elif key in ("fallback", "watch"):
            args += [f"--{key}", val]
        else:
            raise ValueError(f"unknown combo option {opt!r}")
    return name, args


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--combo", action="append", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--error-analysis", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    py, res = sys.executable, Path(args.results)
    for spec in args.combo:
        name, margs = parse(spec)
        out = res / f"final_{name}_s0"
        if run([py, "scripts/make_combo.py", "--out", str(out), *margs]) != 0:
            print(f"!! combo {name} skipped", flush=True)
            continue
        for split in args.splits:
            run([py, "scripts/evaluate_grid.py", "--run", str(out), "--split", split, "--cache-dir", args.cache,
                 "--device", args.device])
        if "val" in args.splits:
            for split in args.splits:
                run([py, "scripts/analyze_selective.py", "--run", str(out), "--eval-split", split])
        if args.error_analysis and "test" in args.splits:
            run([py, "scripts/error_analysis.py", "--run", str(out), "--split", "test", "--cache-dir", args.cache,
                 "--device", args.device])
        print(f"== combo {name} done", flush=True)


if __name__ == "__main__":
    main()
