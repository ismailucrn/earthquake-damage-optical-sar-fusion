# Reliability-gated optical + SAR fusion for earthquake damage mapping

YZM5110 Multimodal Learning, Practical Project (Ismail Uçuran, December 2026).

Repository: https://github.com/ismailucrn/earthquake-damage-optical-sar-fusion (submitted version: tag `v1.2-submission`).

Building damage after the February 2023 earthquakes in Türkiye, from a **pre-event optical** image and a
**post-event SAR** image (BRIGHT dataset, Türkiye subset), with building footprints known. A two-branch UNet
gives each sensor its own encoder (ResNet-34 for optical, EfficientNet-B2 for SAR; main config
`configs/final/gated_het.yaml`, runs `results/final_gated_het_s*`) and fuses them with per-tile weights from a small **reliability gate** (alignment, speckle and
missing-input signals). Temperature-scaled building probabilities decide which buildings to **send to a field
team**, each with a reason ("SAR missing", "high speckle", "optical conflict", ...), and blocks are ranked for
a search-and-rescue coordinator.

- **Report:** [`docs/report/Ucuran_YZM5110_Practical.pdf`](docs/report/Ucuran_YZM5110_Practical.pdf)
  (source [`docs/report/report.md`](docs/report/report.md), built by `scripts/build_report.py`)
- **Result tables:** [`docs/report/tables_final_test.md`](docs/report/tables_final_test.md),
  [`tables_final_val.md`](docs/report/tables_final_val.md); figures in [`docs/report/figures/`](docs/report/figures/)
- **Raw results:** `results/final_*/` (config, seed, git commit, metrics per corruption, calibration, error analysis)

**Main findings (test split).** The full model matches early fusion on clean data and is clearly more robust
over 14 test-time corruptions, but the robustness comes from corruption augmentation with two encoders, not from
the gate. With weak supervision the gate learns to trust optical when SAR is missing and SAR when optical is
missing, which makes the abstention reasons possible. Calibration holds under corruption, and flagging the
least confident 20 % of buildings catches most of the destroyed buildings the model gets wrong. Negative
results are reported in the report: no accuracy gain from the gate, a failed destroyed-class AURC criterion,
worse than optical-only when SAR is missing, and an alignment signal that does not detect shifts. A
speckle-aware SAR input pipeline and a label-aware cross-modal loss were also tried (report §5.7); the first did
not help on BRIGHT's pre-filtered SAR, the second learns a readable cross-sensor disagreement cue for damage.
The earlier ResNet-34/ResNet-34 runs (`results/final_gated_s*`) are reported as the "R34 SAR" variant.

## Layout

```
configs/final/         experiment configs of the reported runs
data/splits/           Türkiye-filtered BRIGHT standard_ML train/val/test lists (data itself is not in git)
src/gated_fusion/      dataset, models (early fusion, two-branch, gate), corruptions, quality signals,
                       losses, metrics, calibration, selective prediction, triage (reasons, blocks), demo logic
scripts/               download, cache, train, evaluate_grid, analyze_selective, error_analysis,
                       benchmark, make_tables, make_figures, build_report, run_queue
notebooks/kaggle/      thin Kaggle notebooks (day-1 cache + baseline, final runs, post-final analysis)
app/demo.py            Gradio demo
results/               metrics JSON per run (checkpoints are not in git)
docs/                  report, runbook, literature notes
tests/                 pytest, CPU only, synthetic data
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # minimum versions; requirements-lock.txt has the exact ones
pip install -r requirements-demo.txt       # demo and figures
pytest -q                                   # CPU, synthetic data, ~2 min

# data (Türkiye tiles only, via HTTP range requests from the Hugging Face mirror of BRIGHT)
python scripts/download_bright_turkey.py --out data/raw
python scripts/prepare_cache.py --raw data/raw --cache data/cache --splits data/splits

# one run: train -> corruption grid on val and test -> calibration/abstention
python scripts/run_queue.py --configs final/gated@0 --cache data/cache --results results --grid-split val test
python scripts/error_analysis.py --run results/final_gated_het_s0 --split test --cache-dir data/cache
python scripts/make_tables.py --final --split test
python scripts/make_figures.py --final --split test
python scripts/build_report.py --pdf
```

The reported runs were trained on Kaggle (2× T4) with `notebooks/kaggle/final_runs.ipynb` and analysed with
`post_final.ipynb`; see [`docs/runbook.md`](docs/runbook.md).

## Small runnable example (no data, CPU, ~3 min)

```bash
python scripts/small_example.py           # synthetic tiles -> cache -> train full model 40 iters ->
                                          # corruption grid (val, test) -> calibration -> error analysis
python scripts/small_example.py --demo    # same, then opens the Gradio demo on the synthetic tiles
```

The numbers are meaningless (tiny budget, random weights); it checks that every step runs and shows what
each one writes (`small_example/run_gated/`).

## Resources and external dependencies

- **Training:** one NVIDIA T4 (16 GB) per run, ~35–42 min per 5,000-iteration run with AMP; the 17 reported
  runs took ~8 h on Kaggle's 2× T4. **Evaluation:** 43–64 ms per 1024² tile on a T4.
  **Demo:** CPU or Apple MPS, ~0.3 s per tile.
- **Data:** ~13 GB of BRIGHT zips are read with HTTP range requests; only the Türkiye members are downloaded
  (~5.9 GB unpacked). ImageNet weights for ResNet-34 come from `segmentation_models_pytorch`.
- **Services:** Hugging Face (data), Kaggle (training), GitHub (code). Nothing else at run time.

## Reproducibility limits

- Data is fetched from the Hugging Face mirror at the revision pinned in `scripts/download_bright_turkey.py`
  (`HF_REVISION`); `--revision main` gets the latest files, which may differ.
- GPU training is not bit-exact across hardware and library versions (cuDNN, AMP). Seeds, configs and the git
  commit of every run are stored in `results/*/run_meta.json`; corruptions at test time are seeded and
  identical for every model. Expect small differences (the seed-to-seed spread is in the tables).
- Kaggle runs used the Kaggle image's PyTorch/CUDA; `requirements-lock.txt` lists the Mac environment used for
  the demo, figures and report.
- Checkpoints are not in git (size). They are in the outputs of the Kaggle notebooks
  `bright-turkey-final-runs` and `bright-turkey-post-final-analysis` (private to the author's account).

## Demo

```bash
pip install -r requirements-demo.txt
python app/demo.py --run demo/final_gated_het_s0 --tiles demo/examples --cache-dir demo --device mps
```

`demo/` holds the trained checkpoint, its calibration and three example tiles, produced by the post-final
notebook (not in git because of size and licence). Pick a tile and an input condition (clean, SAR shift,
strong speckle, optical missing, wrong optical tile, SAR missing, clouds) to see the damage map, the buildings
sent to a field team with reasons, the gate weights and the block visiting order.

## Reused components

| Component | Source | Used for |
|---|---|---|
| UNet, ResNet-34 and EfficientNet-B2 encoders, ImageNet weights | `segmentation_models_pytorch` (MIT) | both branches, early fusion, unimodal models |
| Lovász-softmax loss | Berman et al., CVPR 2018, reference code (MIT), re-implemented in `src/gated_fusion/losses.py` | CE + Lovász loss, as in BRIGHT |
| Train / val / test split lists | BRIGHT repository, `standard_ML` lists (commit `5926914`), filtered to Türkiye by `scripts/make_splits.py` | data splits |
| Dataset | BRIGHT (Chen et al., ESSD 2025) | all experiments |
| Lee filter, ratio-of-averages edges, linear CKA | published formulas (Lee 1980; Touzi et al. 1988; Kornblith et al. 2019), own implementation | SAR input variant, representation analysis |
| Gradio, Playwright | open-source libraries | demo and its recording |

Everything else (corruptions, quality signals, gate, two-branch fusion, calibration, abstention, reasons,
doubt score, analysis and report scripts) is written for this project.

## Data and licence

BRIGHT (Chen et al., ESSD 2025; Zenodo 14619797, mirror `Kullervo/BRIGHT` on Hugging Face). Optical images and
labels CC-BY-NC-4.0, SAR CC-BY-4.0. This repository contains no imagery, only download scripts, split lists
and results.
