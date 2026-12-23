"""Build the report from docs/report/report.md + results/*/ JSON (no number is typed by hand).

    python scripts/build_report.py                  # -> docs/report/build/report.md, .html
    python scripts/build_report.py --pdf            # + Ucuran_YZM5110_Practical.pdf (needs node + playwright)

Template syntax inside report.md:
    {{gated.clean:.3f}}   a value from the context built below (dotted path, optional format)
    {{table:main}}        a generated table (main, grid, gate, selective, errors, reasons, blocks, benchmark)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

import _path  # noqa: F401
import make_tables as mt

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/report"
PDF_NAME = "Ucuran_YZM5110_Practical.pdf"
EA_CONDS = [("clean", "Clean"), ("sar_shift_8", "SAR shift 8 px"), ("sar_speckle_L1", "Speckle L=1"),
            ("optical_missing", "Optical missing"), ("optical_swap", "Optical wrong tile"), ("sar_missing", "SAR missing")]
# The main model uses a SAR-specific encoder (EfficientNet-B2, runs final_*_het_*). results_view() maps it to the
# names the report uses ("gated", "two_branch_aug") and the earlier ResNet-34/ResNet-34 runs to "*_r34".
MAIN_SWAP = {"gated": "gated_het", "two_branch_aug": "two_branch_aug_het"}


def results_view(results: Path, view: Path) -> Path:
    """A directory of symlinks: results as they are, with the main-model names re-pointed (see MAIN_SWAP)."""
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    pat = re.compile(r"final_(.+)_s(\d+)$")
    for item in results.iterdir():
        m = pat.match(item.name)
        name, seed = (m.group(1), m.group(2)) if m else (None, None)
        target = item.name
        if name in MAIN_SWAP:
            target = f"final_{name}_r34_s{seed}"
        (view / target).symlink_to(item.resolve())
        if name in MAIN_SWAP.values():
            main = next(k for k, v in MAIN_SWAP.items() if v == name)
            (view / f"final_{main}_s{seed}").symlink_to(item.resolve())
    return view


EA_MODELS = [("final_gated_s0", "**Full model**"), ("final_gated_r34_s0", "Full design, R34 SAR (previous main)"), ("final_gated_nosup_s0", "Gated + aug, no gate sup. (R34 SAR)"),
             ("final_two_branch_aug_s0", "Two-branch fixed 0.5 + aug (EffNet-B2 SAR)"), ("final_baseline_aug_s0", "Early fusion + aug"),
             ("final_sar_only_s0", "SAR only"), ("final_baseline_s0", "Early fusion (no aug)")]
# models with error analysis on all seeds: same-augmentation comparison averaged over seeds
EA_SEED_MODELS = [("gated", "**Full model**"), ("gated_nosup", "Gated + aug, no gate sup. (R34 SAR)"),
                  ("two_branch_aug", "Two-branch fixed 0.5 + aug (EffNet-B2 SAR)"), ("gated_ev", "Full, evidence gate target (R34 SAR)"),
                  ("gated_r34", "Full design, R34 SAR (previous main)"), ("two_branch_aug_r34", "Two-branch + aug, R34 SAR"),
                  ("gated_sar", "R34 SAR + speckle-aware SAR input"), ("gated_sar_xm", "R34 SAR + SAR input + cross-modal loss")]
# extra methods (section 5.5): test-time combinations of trained runs, the evidence gate target, longer training
EXTRA_MODELS = [("gated_tta", "Full + flip TTA (R34 SAR)"), ("gated_ens", "Full, 3-seed ensemble (R34 SAR)"),
                ("two_branch_aug_ens", "Two-branch + aug, 3-seed ensemble (R34 SAR)"),
                ("gated_fb", "Full + optical fallback (R34 SAR)"), ("gated_ens_fb", "Full, 3-seed ensemble + optical fallback (R34 SAR)"),
                ("gated_ev", "Full, evidence gate target (R34 SAR)"), ("gated_long", "Full, 15k iterations (R34 SAR)"),
                ("two_branch_aug_long", "Two-branch + aug, 15k iterations (R34 SAR)"),
                ("gated_bld_long", "Full, 15k + building loss (R34 SAR)"), ("two_branch_aug_bld_long", "Two-branch + aug, 15k + building loss (R34 SAR)"),
                ("gated_long_ens", "Full, 15k, 3-seed ensemble (R34 SAR)"), ("two_branch_aug_long_ens", "Two-branch + aug, 15k, 3-seed ensemble (R34 SAR)"),
                ("gated_r34", "Full design, R34 SAR (previous main)"), ("two_branch_aug_r34", "Two-branch + aug, R34 SAR"),
                ("gated_sar", "R34 SAR + speckle-aware SAR input"), ("gated_sar_xm", "R34 SAR + SAR input + cross-modal loss")]


def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------- context
def build_context(results: Path, split: str) -> tuple[dict, dict]:
    mt.LABEL = mt.FINAL_LABEL
    runs = mt.collect(results, split, None, prefix="final_", order=mt.FINAL_ORDER)
    extra_runs = mt.collect(results, split, None, prefix="final_", order=[n for n, _ in EXTRA_MODELS])
    ctx: dict = {"split": split}
    for name, r in {**runs, **extra_runs}.items():
        g = r["grid"]
        corr = [v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"]
        d = {"clean": g["clean"]["pixel"]["mIoU"], "corr": float(np.mean(corr)), "seeds": r["n_seeds"],
             "clean_std": r["clean_std"], "corr_std": r["corr_std"], "bf1": g["clean"]["building"]["macro_F1"],
             "cond": {k: v["pixel"]["mIoU"] for k, v in g.items()},
             "iou": g["clean"]["pixel"]["IoU"],
             "ciou": {k: v["pixel"]["IoU"] for k, v in g.items()}}
        if "gate" in g["clean"]:
            d["w"] = {k: v["gate"]["w_opt_mean"] for k, v in g.items() if "gate" in v}
        s = r["selective"]
        if s:
            c = s["conditions"]
            d["T"] = s["temperature"]
            d["ece_clean"] = c["clean"]["ECE_cal"]
            d["ece_corr"] = float(np.mean([v["ECE_cal"] for k, v in c.items() if k != "clean"]))
            d["ece_corr_min"] = float(np.min([v["ECE_cal"] for k, v in c.items() if k != "clean"]))
            d["ece_corr_max"] = float(np.max([v["ECE_cal"] for k, v in c.items() if k != "clean"]))
            for key in ("AURC", "AURC_destroyed", "random_risk_destroyed", "missed_destroyed_caught@10",
                        "missed_destroyed_caught@20", "missed_destroyed_caught@30"):
                d[key.replace("@", "_")] = c["clean"].get(key)
        ctx[name] = d
    # validation means (model choice among the extra methods is made on val, not test)
    ctx["val"] = {}
    for name, r in {**mt.collect(results, "val", None, prefix="final_", order=mt.FINAL_ORDER),
                    **mt.collect(results, "val", None, prefix="final_", order=[n for n, _ in EXTRA_MODELS])}.items():
        g = r["grid"]
        ctx["val"][name] = {"clean": g["clean"]["pixel"]["mIoU"],
                            "corr": float(np.mean([v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"]))}
    ctx["s0"] = {}  # seed-0 numbers of single models, the fair reference for 1-seed extras (TTA, long training)
    for name in ("gated", "two_branch_aug", "gated_r34", "two_branch_aug_r34", "gated_long", "two_branch_aug_long"):
        g = _load(results / f"final_{name}_s0" / f"grid_{split}.json")
        t = _load(results / f"final_{name}_s0" / "train_summary.json") or {}
        if g:
            ctx["s0"][name] = {"clean": g["clean"]["pixel"]["mIoU"], "best_iter": t.get("best_iter"),
                               "corr": float(np.mean([v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"]))}
    for name in ("gated_long", "two_branch_aug_long"):
        its = [(_load(d / "train_summary.json") or {}).get("best_iter") for d in sorted(results.glob(f"final_{name}_s[0-9]*"))]
        its = [i for i in its if i is not None]
        if its and name in ctx:
            ctx[name]["best_iters"] = " / ".join(f"{i:,}" for i in its)
            ctx[name]["best_iter_min"], ctx[name]["best_iter_max"] = f"{min(its):,}", f"{max(its):,}"
    ctx["val_best_corr"] = max(ctx["val"], key=lambda n: ctx["val"][n]["corr"]) if ctx["val"] else ""
    # per-seed corrupted means of the key models (for the S2 criterion)
    for name in ("baseline", "gated", "two_branch_aug", "gated_nosup", "gated_long", "two_branch_aug_long",
                 "gated_r34", "two_branch_aug_r34", "gated_sar", "gated_sar_xm"):
        vals = []
        for dd in sorted(results.glob(f"final_{name}_s[0-9]*")):
            g = _load(dd / f"grid_{split}.json")
            if g:
                vals.append(float(np.mean([v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"])))
        if vals and name in ctx:
            ctx[name]["corr_seeds_min"], ctx[name]["corr_seeds_max"] = min(vals), max(vals)
    bench = _load(results / "benchmark_t4.json") or []
    ctx["bench"] = {Path(b["model"]).name: b for b in bench}
    for extra_bench in ("benchmark_het_t4.json", "benchmark_sar_t4.json"):  # later runs: add models not yet listed
        for b in _load(results / extra_bench) or []:
            ctx["bench"].setdefault(Path(b["model"]).name, b)
    for main, het in MAIN_SWAP.items():  # main model names point at the EfficientNet-B2 SAR runs (see results_view)
        if het in ctx["bench"] and main in ctx["bench"]:
            ctx["bench"][f"{main}_r34"] = ctx["bench"][main]
            ctx["bench"][main] = ctx["bench"].pop(het)
    # representation analyses of the SAR-pipeline round
    ctx["sardata"] = _load(results / "sar_data_check.json") or {}
    rep_val = _load(results / "representation_val.json") or {}
    ctx["cka"] = {k.removeprefix("final_"): {"scales": v, "mean": float(np.mean(v)), "deep": v[-1], "first": v[0], "second": v[1]}
                  for k, v in rep_val.get("opt_vs_sar", {}).items()}
    ctx["cka_pairs"] = {k.split(":")[0].removeprefix("final_").rsplit("_s", 1)[0]:
                        {b: {"scales": v, "mean": float(np.mean(v)), "deep": v[-1], "first": v[0], "second": v[1]} for b, v in d.items()}
                        for k, d in rep_val.get("pairs", {}).items()}
    xm = [_load(d / f"cross_modal_{split}.json") for d in sorted(results.glob("final_gated_sar_xm_s[0-9]*"))]
    xm = [x for x in xm if x]
    if xm:
        ctx["xm"] = {cond: {c: float(np.mean([x[cond][c] for x in xm if x[cond][c] is not None]))
                            for c in ("intact", "damaged", "destroyed")} for cond in xm[0]}
        ctx["xm"]["seeds"] = len(xm)
    ea = {}
    for run, _ in EA_MODELS:
        e = _load(results / run / f"error_analysis_{split}.json")
        if e:
            ea[run] = e
    ctx["ea"] = {}
    if "final_gated_s0" in ea:
        e = ea["final_gated_s0"]
        c = e["conditions"]
        ab = c["clean"]["errors"]["abstained"]
        ctx["ea"] = {
            "n": c["clean"]["n_buildings"], "coverage": c["clean"]["coverage"],
            "acc_accepted": c["clean"]["accuracy_accepted"],
            "abstained": sum(ab.values()), "abstained_correct": ab["correct"],
            "threshold": e["confidence_threshold"], "T": e["temperature"],
            "shift_max": e["reason_thresholds"]["shift_max"],
            "agree": {k: v["reason_agreement"] for k, v in c.items()},
            "missed_d": {k: v["errors"]["accepted"]["missed_destroyed"] for k, v in c.items()},
            "cov": {k: v["coverage"] for k, v in c.items()},
            "top10": {k: v["blocks"]["destroyed_in_top10pct_blocks"] for k, v in c.items()},
        }
    ctx["eam"] = {}
    for run, e in ea.items():
        c = e["conditions"]
        ctx["eam"][run.replace("final_", "").rsplit("_s", 1)[0]] = {
            "missed_d": {k: v["errors"]["accepted"]["missed_destroyed"] for k, v in c.items()},
            "missed_total": sum(v["errors"]["accepted"]["missed_destroyed"] for v in c.values()),
            "cov": {k: v["coverage"] for k, v in c.items()},
            "top10": {k: v["blocks"]["destroyed_in_top10pct_blocks"] for k, v in c.items()}}
    ctx["eas"], extra_seeds = seed_context(results, split)
    ctx["doubt"] = doubt_context(results)
    if "final_baseline_s0" in ea:
        c = ea["final_baseline_s0"]["conditions"]
        ctx["ea_base"] = {"missed_d": {k: v["errors"]["accepted"]["missed_destroyed"] for k, v in c.items()},
                          "cov": {k: v["coverage"] for k, v in c.items()},
                          "top10": {k: v["blocks"]["destroyed_in_top10pct_blocks"] for k, v in c.items()}}
    return ctx, {"runs": runs, "ea": ea, "eas": extra_seeds, "extra": extra_runs}


def seed_context(results: Path, split: str) -> tuple[dict, dict]:
    """Missed destroyed buildings (accepted as intact) per condition, mean and SD over all seeds with an error analysis."""
    ctx, per_model = {}, {}
    names = dict.fromkeys([n for n, _ in EA_SEED_MODELS] + [n for n, _ in EXTRA_MODELS])
    for name in names:
        es = [e for d in sorted(results.glob(f"final_{name}_s[0-9]*"))
              if (e := _load(d / f"error_analysis_{split}.json"))]
        if not es:
            continue
        missed = {c: [e["conditions"][c]["errors"]["accepted"]["missed_destroyed"] for e in es]
                  for c in es[0]["conditions"] if all(c in e["conditions"] for e in es)}
        cov = {c: [e["conditions"][c]["coverage"] for e in es] for c in missed}
        totals = [sum(missed[c][i] for c in missed) for i in range(len(es))]
        ctx[name] = {"n": len(es), "missed_total": float(np.mean(totals)), "missed_total_sd": float(np.std(totals)),
                     "totals": " / ".join(str(t) for t in totals),
                     "missed_d": {c: float(np.mean(v)) for c, v in missed.items()},
                     "missed_sd": {c: float(np.std(v)) for c, v in missed.items()},
                     "cov": {c: float(np.mean(v)) for c, v in cov.items()}}
        per_model[name] = {"missed": missed, "cov": cov}
    return ctx, per_model


def table_extra(runs: dict, extra: dict, eas: dict) -> list[str]:
    """Extra methods next to their reference rows: pixel mIoU, calibration, abstention, missed destroyed."""
    head = ("| Method | seeds | clean mIoU | mean of 14 corruptions | SAR missing | speckle L=1 | ECE (corr.) | "
            "AURC destroyed | caught @20 % | IoU damaged / destroyed | missed destroyed (sum) |")
    rows = [head, "|" + "---|" * 11]
    ref = [("optical_only", "Optical only (reference)"), ("two_branch_aug", "Two-branch + aug, EffNet-B2 SAR (reference)"),
           ("gated", "**Full model, EffNet-B2 SAR (reference)**"), ("two_branch_aug_r34", "Two-branch + aug, R34 SAR (reference for R34 rows)"),
           ("gated_r34", "Full design, R34 SAR (reference for R34 rows)")]
    seen = {n for n, _ in ref}
    for name, lab in ref + [(n, lab) for n, lab in EXTRA_MODELS if n not in seen]:
        r = runs.get(name) or extra.get(name)
        if not r:
            continue
        g = r["grid"]
        corr = float(np.mean([v["pixel"]["mIoU"] for k, v in g.items() if k != "clean"]))
        sel = r["selective"]["conditions"] if r["selective"] else {}
        ece_c = (f"{np.mean([v['ECE_cal'] for k, v in sel.items() if k != 'clean']):.3f}" if sel else "–")
        cl = sel.get("clean", {})
        aurc = f"{cl['AURC_destroyed']:.3f}" if cl.get("AURC_destroyed") is not None else "–"
        cau = f"{cl['missed_destroyed_caught@20']:.2f}" if cl.get("missed_destroyed_caught@20") is not None else "–"
        md = f"{eas[name]['missed_total']:.0f}" if name in eas else "–"
        ci = g["clean"]["pixel"]["IoU"]
        iou = f"{ci['damaged']:.2f} / {ci['destroyed']:.2f}"
        seeds = "3 combined" if "_ens" in name else str(r["n_seeds"])
        rows.append(f"| {lab} | {seeds} | {g['clean']['pixel']['mIoU']:.3f} | {corr:.3f} | "
                    f"{g.get('sar_missing', {}).get('pixel', {}).get('mIoU', float('nan')):.3f} | "
                    f"{g.get('sar_speckle_L1', {}).get('pixel', {}).get('mIoU', float('nan')):.3f} | {ece_c} | {aurc} | {cau} | {iou} | {md} |")
    return rows


DOUBT_MODELS = [("gated", "**Full model**"), ("two_branch_aug", "Two-branch + aug (EffNet-B2 SAR)"),
                ("gated_long", "Full, 15k iterations (R34 SAR)"), ("two_branch_aug_long", "Two-branch + aug, 15k iterations (R34 SAR)"),
                ("gated_long_ens", "Full, 15k, 3-seed ensemble (R34 SAR)"), ("gated_r34", "Full design, R34 SAR (previous main)"),
                ("gated_sar", "R34 SAR + speckle-aware SAR input"), ("gated_sar_xm", "R34 SAR + SAR input + cross-modal loss")]
DOUBT_RULES = ("max_prob", "doubt", "doubt_matched")


def doubt_context(results: Path) -> dict:
    """Mean over seeds of the doubt_test.json summaries (learned abstention vs top probability)."""
    out = {}
    for name, _ in DOUBT_MODELS:
        ds = [d for x in sorted(results.glob(f"final_{name}_s[0-9]*")) if (d := _load(x / "doubt_test.json"))]
        if not ds:
            continue
        out[name] = {"n": len(ds)}
        for rule in DOUBT_RULES:
            out[name][rule] = {k.replace("@", "_"): float(np.mean([d["summary"][rule][k] for d in ds]))
                               for k in ds[0]["summary"][rule]}
        sels = [sel for x in sorted(results.glob(f"final_{name}_s[0-9]*")) if (sel := _load(x / "selective_test.json"))]
        if sels:  # random abstention keeps the full-coverage risk: the reference for AURC
            out[name]["random_AURC_destroyed"] = float(np.mean([np.nanmean([c["random_risk_destroyed"]
                                                                            for c in sel["conditions"].values()])
                                                                for sel in sels]))
        sm = [d["conditions"]["sar_missing"] for d in ds if "sar_missing" in d["conditions"]]
        if sm:
            out[name]["sar_missing"] = {r: float(np.mean([c[r]["missed_destroyed"] for c in sm])) for r in DOUBT_RULES}
            out[name]["sar_missing_cov"] = {r: float(np.mean([c[r]["coverage"] for c in sm])) for r in DOUBT_RULES}
    return out


def table_doubt(dc: dict) -> list[str]:
    rows = ["| Model (seeds) | rule | coverage | missed destroyed, sum over 15 conditions | AURC destroyed (random) | caught @20 % |",
            "|---|---|---|---|---|---|"]
    lab = {"max_prob": "top probability", "doubt": "doubt (val threshold)", "doubt_matched": "doubt (same coverage)"}
    for name, mlab in DOUBT_MODELS:
        if name not in dc:
            continue
        for i, rule in enumerate(DOUBT_RULES):
            r = dc[name][rule]
            first = f"{mlab} ({dc[name]['n']})" if i == 0 else ""
            rnd = dc[name].get("random_AURC_destroyed")
            aurc = f"{r['mean_AURC_destroyed']:.3f}" + (f" ({rnd:.3f})" if rnd is not None and i == 0 else "")
            rows.append(f"| {first} | {lab[rule]} | {r['mean_coverage']:.2f} | {r['missed_destroyed_sum']:.0f} | "
                        f"{aurc} | {r['mean_caught_20']:.2f} |")
    return rows


def table_errors_seeds(eas: dict) -> list[str]:
    """Mean ± SD over seeds of destroyed buildings accepted as intact (mean coverage in brackets)."""
    rows = ["| Model (seeds) | " + " | ".join(lab for _, lab in EA_CONDS) + " | sum |", "|" + "---|" * (len(EA_CONDS) + 2)]
    for name, mlab in EA_SEED_MODELS:
        if name not in eas:
            continue
        m, cv = eas[name]["missed"], eas[name]["cov"]
        n = len(next(iter(m.values())))
        cells = [f"{np.mean(m[c]):.0f} ± {np.std(m[c]):.0f} ({np.mean(cv[c]):.2f})" if c in m else "–" for c, _ in EA_CONDS]
        tot = [sum(m[c][i] for c in m) for i in range(n)]
        rows.append(f"| {mlab} ({n}) | " + " | ".join(cells) + f" | {np.mean(tot):.0f} ± {np.std(tot):.0f} |")
    return rows


# --------------------------------------------------------------------------- tables
def table_errors(ea: dict) -> list[str]:
    """Destroyed buildings accepted as intact (no flag), with coverage in brackets, per model and condition."""
    head = "| Model | " + " | ".join(lab for _, lab in EA_CONDS) + " |"
    rows = [head, "|" + "---|" * (len(EA_CONDS) + 1)]
    for run, mlab in EA_MODELS:
        if run not in ea:
            continue
        cells = []
        for cond, _ in EA_CONDS:
            c = ea[run]["conditions"].get(cond)
            cells.append(f"{c['errors']['accepted']['missed_destroyed']} ({c['coverage']:.2f})" if c else "–")
        rows.append(f"| {mlab} | " + " | ".join(cells) + " |")
    return rows


def table_reasons(ea: dict) -> list[str]:
    if "final_gated_s0" not in ea:
        return []
    e = ea["final_gated_s0"]
    names = e["reasons"]
    rows = ["| Condition | flagged | expected reason | agreement | " + " | ".join(n.replace("_", " ") for n in names) + " |",
            "|" + "---|" * (4 + len(names))]
    for cond, lab in EA_CONDS:
        c = e["conditions"].get(cond)
        if not c:
            continue
        r = c["reasons_abstained"]
        rows.append(f"| {lab} | {sum(r.values())} | {c['expected_reason'].replace('_', ' ')} | {mt._f(c['reason_agreement'], 2)} | "
                    + " | ".join(str(r[n]) for n in names) + " |")
    return rows


def table_categories(ea: dict) -> list[str]:
    if "final_gated_s0" not in ea:
        return []
    c = ea["final_gated_s0"]["conditions"]["clean"]["errors"]
    cats = list(c["accepted"])
    rows = ["| | " + " | ".join(k.replace("_", " ") for k in cats) + " |", "|" + "---|" * (len(cats) + 1)]
    for part in ("accepted", "abstained"):
        rows.append(f"| {'accepted' if part == 'accepted' else 'sent to field team'} | "
                    + " | ".join(str(c[part][k]) for k in cats) + " |")
    return rows


def table_benchmark(bench: dict, runs: dict) -> list[str]:
    rows = ["| Model | params (M) | ms / 1024² tile (T4, AMP) | peak memory (MB) | gate share |", "|---|---|---|---|---|"]
    for key, b in bench.items():
        lab = mt.FINAL_LABEL.get(key) or dict(EXTRA_MODELS).get(key, key)
        share = f"{100 * b['gate_share']:.1f} %" if "gate_share" in b else "–"
        rows.append(f"| {lab} | {b['params_M']:.1f} | {b['ms_per_tile']:.0f} | {b['peak_mem_MB']:.0f} | {share} |")
    return rows


def table_blocks(ea: dict) -> list[str]:
    """Share of all destroyed buildings inside the top-10 % ranked blocks, per model and condition."""
    rows = ["| Model | " + " | ".join(lab for _, lab in EA_CONDS) + " |", "|" + "---|" * (len(EA_CONDS) + 1)]
    for run, mlab in EA_MODELS:
        if run not in ea:
            continue
        cells = [f"{ea[run]['conditions'][c]['blocks']['destroyed_in_top10pct_blocks']:.2f}"
                 if c in ea[run]["conditions"] else "–" for c, _ in EA_CONDS]
        rows.append(f"| {mlab} | " + " | ".join(cells) + " |")
    return rows


# --------------------------------------------------------------------------- render
def _get(ctx: dict, path: str):
    cur = ctx
    for part in path.split("."):
        cur = cur[part] if isinstance(cur, dict) else getattr(cur, part)
    return cur


def render(text: str, ctx: dict, extra: dict) -> str:
    tables = {
        "main": lambda: mt.table_main(extra["runs"]), "grid": lambda: mt.table_grid(extra["runs"]),
        "gate": lambda: mt.table_gate(extra["runs"]), "selective": lambda: mt.table_selective(extra["runs"]),
        "errors": lambda: table_errors(extra["ea"]),
        "errors_seeds": lambda: table_errors_seeds(extra["eas"]),
        "doubt": lambda: table_doubt(ctx["doubt"]),
        "extra": lambda: table_extra(extra["runs"], extra["extra"], ctx["eas"]), "reasons": lambda: table_reasons(extra["ea"]),
        "categories": lambda: table_categories(extra["ea"]), "blocks": lambda: table_blocks(extra["ea"]),
        "benchmark": lambda: table_benchmark(ctx["bench"], extra["runs"]),
    }

    def sub(m: re.Match) -> str:
        expr = m.group(1).strip()
        if expr.startswith("table:"):
            return "\n".join(tables[expr[6:]]())
        path, _, fmt = expr.partition(":")
        # keys may contain '@'-free names like sar_shift_8; allow bracket-free dotted access
        val = _get(ctx, path)
        if fmt.endswith("%"):
            return format(val, fmt)
        return format(val, fmt) if fmt else str(val)

    return re.sub(r"\{\{(.+?)\}\}", sub, text)


def to_pdf(html: Path, pdf: Path) -> None:
    js = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://{html}', {{ waitUntil: 'load' }});
  await p.pdf({{ path: '{pdf}', format: 'A4', printBackground: true,
    margin: {{ top: '22mm', bottom: '22mm', left: '22mm', right: '22mm' }},
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:9px;width:100%;text-align:center;color:#000;'
      + 'font-family:\\'Latin Modern Roman\\', serif"><span class="pageNumber"></span></div>' }});
  await b.close();
}})();
"""
    subprocess.run(["node", "-e", js], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--src", default=str(REPORT / "report.md"))
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--student-id", default="", help="printed on page 1 of the submitted PDF only")
    ap.add_argument("--pdf-name", default=PDF_NAME)
    ap.add_argument("--figures", action="store_true", help="also regenerate the result figures (make_figures.py)")
    ap.add_argument("--build-dir", default=str(REPORT / "build"), help="where the rendered markdown/HTML go")
    args = ap.parse_args()
    view = results_view(Path(args.results), Path(args.build_dir) / "results_view")
    if args.figures:
        for split in ("val", "test"):
            subprocess.run(["python", str(ROOT / "scripts/make_figures.py"), "--results", str(view), "--final",
                            "--split", split, "--out", str(REPORT / "figures")], check=True)
    ctx, extra = build_context(view, args.split)
    ctx["student_id"] = f" ({args.student_id})" if args.student_id else ""
    md = render(Path(args.src).read_text(), ctx, extra)
    build = Path(args.build_dir)
    build.mkdir(parents=True, exist_ok=True)
    out_md = build / "report.md"
    out_md.write_text(md)
    if shutil.which("pandoc"):
        html = build / "report.html"
        subprocess.run(["pandoc", str(out_md), "-o", str(html), "--standalone", "--embed-resources",
                        "--resource-path", str(REPORT), "--css", str(REPORT / "report.css"),
                        "--metadata", "pagetitle=YZM5110 Practical"], check=True)
        if args.pdf:
            to_pdf(html.resolve(), (REPORT / args.pdf_name).resolve())
            print(REPORT / args.pdf_name)
    print(out_md)


if __name__ == "__main__":
    main()
