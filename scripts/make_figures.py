"""Report figures from results/*/ JSON (same sources as make_tables.py, nothing typed by hand).

    python scripts/make_figures.py --final --split test --out docs/report/figures

Figures (PNG, 200 dpi):
  robustness_<split>.png   mIoU vs SAR shift and vs speckle looks, one line per model (seed mean)
  gate_weights_<split>.png mean optical gate weight per test condition, gated models
  triage_<split>.png       share of misclassified destroyed buildings sent to a field team
                           at 10/20/30 % budget vs random flagging
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from make_tables import FINAL_ORDER, ORDER, collect

# validated categorical slots (light surface), fixed order: entity keeps its colour
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
_ROLE = {"gated": 0, "baseline": 1, "sar_only": 2, "two_branch_aug": 3, "gated_nosup": 4,
         "gated_v2": 0, "two_branch_aug_v2": 3, "gated_v2_nosup": 4}


def color(m: str) -> str:
    return SLOTS[_ROLE.get(m, 4)]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NEUTRAL = "#9c9c9c"
SHORT = {
    "baseline": "Early fusion", "sar_only": "SAR only", "two_branch_aug": "Two-branch + aug",
    "gated": "Gated (full)", "gated_nosup": "Gated, no gate sup. (R34 SAR)", "gated_v2": "Gated (full)",
    "two_branch_aug_v2": "Two-branch + aug", "gated_v2_nosup": "Gated, no gate sup.",
}
SHIFT = [("clean", 0), ("sar_shift_2", 2), ("sar_shift_4", 4), ("sar_shift_8", 8), ("sar_shift_16", 16)]
SPECKLE = [("clean", "none"), ("sar_speckle_L8", "8"), ("sar_speckle_L4", "4"), ("sar_speckle_L2", "2"),
           ("sar_speckle_L1", "1")]
GATE_CONDS = [("clean", "Clean"), ("sar_shift_16", "SAR shift 16 px"), ("sar_speckle_L1", "Speckle L=1"),
              ("optical_cloud_50", "Clouds 50 %"), ("optical_swap", "Optical wrong tile"),
              ("optical_missing", "Optical missing"), ("sar_missing", "SAR missing")]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(NEUTRAL)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def robustness(runs: dict, models: list[str], out: Path, plt) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    vals = [runs[m]["grid"][c]["pixel"]["mIoU"] for m in models for c, _ in SHIFT + SPECKLE if c in runs[m]["grid"]]
    pad = 0.05 * (max(vals) - min(vals) + 1e-6)
    axes[0].set_ylim(min(vals) - pad, max(vals) + pad)  # fixed before labels are spaced
    for ax, steps, xlabel in [(axes[0], SHIFT, "SAR shift (px)"), (axes[1], SPECKLE, "Speckle looks L (lower = noisier)")]:
        x = np.arange(len(steps))
        ends = []
        for i, m in enumerate(models):
            g = runs[m]["grid"]
            y = [g[c]["pixel"]["mIoU"] for c, _ in steps if c in g]
            ax.plot(x[: len(y)], y, color=color(m), linewidth=2, marker="o", markersize=4)
            ends.append((y[-1], SHORT.get(m, m), color(m)))
        # direct labels at line ends: spread apart by a fraction of the y range, cluster kept
        # centred on the data, thin leader line when a label moved off its point
        lo, hi = ax.get_ylim()
        gap = 0.07 * (hi - lo)
        ends.sort()
        ys = [e[0] for e in ends]
        pos = list(ys)
        for k in range(1, len(pos)):
            pos[k] = max(pos[k], pos[k - 1] + gap)
        shift = np.mean(ys) - np.mean(pos)
        pos = [v + shift for v in pos]
        for k in range(1, len(pos)):  # re-check after centring (keeps order and spacing)
            pos[k] = max(pos[k], pos[k - 1] + gap)
        for (yv, name, col), yl in zip(ends, pos):
            ax.annotate(name, (x[-1], yv), xytext=(x[-1] + 0.35, yl), fontsize=7.5, color=INK, va="center",
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=col, linewidth=0.8, shrinkA=0, shrinkB=3))
        ax.set_ylim(min(lo, min(pos) - gap / 2), max(hi, max(pos) + gap / 2))
        ax.set_xticks(x, [str(s) for _, s in steps])
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
        ax.set_xlim(-0.2, len(steps) - 1 + 1.6)
        _style(ax)
    axes[0].set_ylabel("mIoU (footprint pixels)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def gate_weights(runs: dict, models: list[str], out: Path, plt) -> None:
    gated = [m for m in models if "gate" in runs[m]["grid"]["clean"]]
    if not gated:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(GATE_CONDS))
    h = 0.8 / len(gated)
    for i, m in enumerate(gated):
        g = runs[m]["grid"]
        w = [g[c]["gate"]["w_opt_mean"] if c in g and "gate" in g[c] else np.nan for c, _ in GATE_CONDS]
        ax.barh(y + (i - (len(gated) - 1) / 2) * h, w, height=h - 0.04, color=color(m),
                label=SHORT.get(m, m))
    ax.axvline(0.5, color=NEUTRAL, linewidth=1, linestyle="--")
    ax.text(0.5, len(GATE_CONDS) - 0.35, " equal weights", color=INK2, fontsize=7.5)
    ax.set_yticks(y, [lab for _, lab in GATE_CONDS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("mean optical weight $w_{opt}$  (SAR weight = 1 − $w_{opt}$)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def triage(runs: dict, models: list[str], out: Path, plt) -> None:
    have = [m for m in models if runs[m]["selective"] and "clean" in runs[m]["selective"]["conditions"]]
    if not have:
        return
    budgets = [10, 20, 30]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(budgets))
    w = 0.8 / len(have)
    for i, m in enumerate(have):
        c = runs[m]["selective"]["conditions"]["clean"]
        v = [c.get(f"missed_destroyed_caught@{b}", np.nan) for b in budgets]
        ax.bar(x + (i - (len(have) - 1) / 2) * w, v, width=w - 0.03, color=color(m), label=SHORT.get(m, m))
    for j, b in enumerate(budgets):  # random flagging catches the budget share in expectation
        ax.hlines(b / 100, j - 0.45, j + 0.45, color=INK, linewidth=1.2, linestyle=":", zorder=3)
    ax.text(len(budgets) - 1 + 0.47, budgets[-1] / 100, "random", color=INK2, fontsize=7.5, va="center")
    ax.set_xticks(x, [f"{b} % flagged" for b in budgets])
    ax.set_ylim(0, 1)
    ax.set_ylabel("misclassified destroyed\nbuildings caught", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--split", default="val")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--models", nargs="*", help="up to four model names (default depends on --final)")
    ap.add_argument("--out", default="docs/report/figures")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    prefix, order = ("final_", FINAL_ORDER) if args.final else ("", ORDER)
    runs = collect(Path(args.results), args.split, None, prefix, order)
    default = (["baseline", "sar_only", "two_branch_aug", "gated"] if args.final
               else ["baseline", "sar_only", "two_branch_aug_v2", "gated_v2"])
    models = [m for m in (args.models or default) if m in runs][:4]
    if not models:
        raise SystemExit(f"no runs with grid_{args.split}.json under {args.results}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    robustness(runs, models, out / f"robustness_{args.split}.png", plt)
    gate_models = [m for m in (["gated", "gated_nosup"] if args.final else ["gated_v2", "gated_v2_nosup"]) if m in runs]
    gate_weights(runs, gate_models, out / f"gate_weights_{args.split}.png", plt)
    triage(runs, models, out / f"triage_{args.split}.png", plt)
    print("\n".join(str(p) for p in sorted(out.glob(f"*_{args.split}.png"))))


if __name__ == "__main__":
    main()
