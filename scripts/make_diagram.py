"""Architecture diagram for the report (matplotlib, no extra tools).

    python scripts/make_diagram.py --out docs/report/figures/architecture.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

INK, INK2, EDGE = "#191919", "#555555", "#9c9c9c"
FILL = {"input": "#eef4fc", "model": "#ffffff", "gate": "#fff4e0", "out": "#eaf7f1"}
ACCENT = {"input": "#257de0", "model": "#666666", "gate": "#f2a600", "out": "#00b894"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/report/figures/architecture.png")
    ap.add_argument("--sar-encoder", default="ResNet-34 or\nEfficientNet-B2",
                    help="text in the SAR encoder box (the slides show only the main model's EfficientNet-B2)")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, kind, size=8.2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=FILL[kind], ec=ACCENT[kind], lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                fontweight="bold" if bold else "normal", linespacing=1.25)
        return (x, y, w, h)

    def arrow(p, q, style="-|>", color=EDGE, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=1.2,
                                     linestyle=ls, shrinkA=2, shrinkB=2))

    # inputs
    box(1, 32, 15, 10, "Pre-event optical\n(Maxar RGB)\nImageNet statistics", "input", size=7.6)
    box(1, 4, 15, 10, "Post-event SAR\n(Capella / Umbra)\nspeckle-aware channels:\nlog · Lee · CV · ROA", "input", size=7.0)
    ax.text(8.5, 23, "+ building footprint\nmask (OSM / cadastre)\nas an extra channel\nof both encoders",
            ha="center", va="center", fontsize=7, color=INK2, linespacing=1.3)
    # encoders and quality signals
    box(22, 32, 16, 10, "Optical encoder\nResNet-34", "model")
    box(22, 4, 16, 10, f"SAR encoder\n{args.sar_encoder}", "model", size=7.8)
    box(22, 18, 16, 10, "Quality signals\nalignment · speckle (ENL)\nmissing flags", "gate", size=7.2)
    arrow((16.5, 37), (21.5, 37))
    arrow((16.5, 9), (21.5, 9))
    arrow((16.5, 33), (21.5, 26), color=ACCENT["gate"])
    arrow((16.5, 13), (21.5, 20), color=ACCENT["gate"])
    # training-only cross-modal loss between the two encoders (common embeddings)
    ax.plot([38.6, 41, 41, 38.6], [35, 35, 11, 11], color=ACCENT["input"], lw=1.1, ls="--")
    ax.text(41.6, 2.2, "training only: cross-modal loss\n(agree on intact, differ on damaged)",
            fontsize=6.3, color=ACCENT["input"], ha="left", va="center", linespacing=1.2)
    # gate
    box(44, 18, 13, 10, "Reliability gate\nMLP → softmax\n(w_opt, w_sar)", "gate", size=7.6)
    arrow((38.5, 23), (43.5, 23), color=ACCENT["gate"])
    arrow((38.5, 33), (46, 28.5), color=EDGE, ls=":")
    arrow((38.5, 13), (46, 17.5), color=EDGE, ls=":")
    ax.text(43, 32.5, "pooled features", fontsize=6.5, color=INK2, ha="left")
    # fusion + decoder (tall box: encoders enter top and bottom, gate in the middle)
    box(62, 4, 15, 38, "Fusion at\nevery scale\n\nF = w_opt · F_opt\n+ w_sar · F_sar\n\nshared\nUNet decoder\n\n→ damage\nprobabilities\nper pixel",
        "model", size=7.4)
    arrow((38.5, 37), (61.5, 37))
    arrow((38.5, 9), (61.5, 9))
    arrow((57.5, 23), (61.5, 23), color=ACCENT["gate"])
    # outputs
    box(82, 31, 17, 11, "Per building:\nmean probabilities,\ntemperature T (val)", "out", size=7.3)
    box(82, 17.5, 17, 9, "conf ≥ τ: accept\nintact / damaged /\ndestroyed", "out", size=7.2)
    box(82, 2, 17, 11, "conf < τ: send a\nfield team, with a\nreason from the\nquality signals;\nblock visiting order", "out", size=6.9)
    arrow((77.5, 36.5), (81.5, 36.5), color=ACCENT["out"])
    arrow((90.5, 30.5), (90.5, 27), color=ACCENT["out"])
    ax.plot([81.6, 79.8, 79.8], [33, 33, 7.5], color=ACCENT["out"], lw=1.2)  # around the accept box
    arrow((79.8, 7.5), (81.6, 7.5), color=ACCENT["out"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
