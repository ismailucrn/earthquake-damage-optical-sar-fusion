# Literature scan: optical + SAR damage mapping, reliability-aware fusion, abstention (18 Dec 2026)

Short scan for the related-work section. Each entry: what it does, how we relate. Numbers
are as reported by the authors; they are **not** directly comparable to ours (see notes).

## Dataset and benchmark

- **BRIGHT** — Chen, Song, Dietrich, Broni-Bediako, Xuan, Wang, Shao, Wei, Xia, Lan, Schindler,
  Yokoya. *BRIGHT: A globally distributed multimodal building damage assessment dataset with
  very-high-resolution for all-weather disaster response.* ESSD 17, 6217 (2025);
  arXiv 2501.06019. Official data of the 2025 IEEE GRSS DFC Track II.
  - Standard split, 4 classes (incl. background), mIoU: UNet 64.94 … ChangeMamba 67.63.
  - Turkey-EQ-2023 per event (same models, trained on all events): 48.6–52.7 mIoU.
  - Table 7 (footprints given, damage-only): SAR only → optical + SAR, UNet 69.84 → 72.41,
    DeepLabV3+ 72.19 → 73.93; i.e. with footprints known the optical gain is small (~2 points).
    **This is the closest reference for our `footprint` setting and for the I10 unimodal result.**
  - Registration: manual alignment, proxy RMSE ≈ 1 px; "minor alignment errors may persist" and
    SAR can be distorted in places. They do not test larger misalignment or missing inputs.
  - Not comparable to our numbers: they train on all events (we use Turkey only, 777 train tiles),
    50k iterations (we use ~5k), their mIoU averages in the easy background class (ours does not)
    and Table 7 is computed over all events.
- **2026 BRIGHT Challenge report** — Chen, Huang, Wang, et al. *Advancing All-Weather Building
  Damage Mapping to the Instance Level.* arXiv 2607.22746 (2026). Instance-level (mAP). Pairs are
  pre-registered; misalignment, missing modality and uncertainty are **not** analysed. The
  runner-up notes a steep precision–recall trade-off for *damaged*, i.e. calibration is a
  bottleneck. → Our gap: robustness to misaligned / missing inputs + calibrated abstention.

## Optical + SAR fusion for damage

- **ADSFNet** — Zhu & Lan. *Multimodal Building Damage Assessment Method Fusing Adaptive Attention
  Mechanism and State-Space Modeling.* Sensors 26(2):638 (2026). Difference-attention fusion with
  pre-event building priors + Mamba/CNN hybrid; 71.36 overall score on BRIGHT. Clean-data accuracy
  focus; no degraded-input tests.
- **Russo, Tapete, Ullo, Gamba.** *A Deep Learning Framework for Rapid Building Damage Detection
  through Multimodal Data Fusion: Application to the 2025 Myanmar Earthquake.* ISPRS Annals
  XI-3-2026, 927. Early vs middle vs late fusion (ResNet-18), footprints as prior, binary damage;
  middle fusion best. Supports our choice of a two-branch (middle) fusion with footprint input.

## Reliability / quality-aware fusion

- **QDFNet** — Zhao, Xu, Lu, Li, Tang. *Towards Robust Optical–SAR Object Detection under Missing
  Modalities: A Dynamic Quality-Aware Fusion Framework.* arXiv 2512.22447. Reconstructs a missing
  modality, scores feature reliability against learned reference tokens, weights channels by it.
  Object detection, learned (implicit) quality. → We use **explicit, cheap, interpretable** signals
  (edge NCC alignment, ENL speckle, missing flags) plus pooled features, a per-tile scalar weight,
  and optional supervision of the weight from the known corruption. Explicit signals are what make
  the abstention reasons possible.

## Abstention / selective prediction

- **SHRUG-FM** — Gonzalez-Calabuig, Cohrs, Nedungadi, et al. *Reliability-Aware Foundation Models
  for Earth Observation.* arXiv 2511.10370. Abstains using input-level OOD, embedding OOD and model
  uncertainty, with a shallow decision tree so abstentions are explainable (burn scars, floods,
  landslides). **Closest idea to our abstention reasons.** Difference: our reasons come from the
  fusion gate's own quality signals for a two-sensor input, and we *measure* reason correctness
  against the known injected corruption; unit of decision is a building, aimed at field triage.
- **Soft Dice Confidence** — Borges, Pacheco, Silva. arXiv 2402.10665. Image-level selective
  prediction for segmentation under Dice. We decide per building (footprint-averaged
  probabilities), closer to classification-style selective prediction (risk–coverage, AURC).

## Positioning (one paragraph for the report)

Prior optical+SAR damage work optimises clean accuracy on pre-registered pairs. BRIGHT and its
challenge report name registration error and calibration as open problems but do not test them.
Quality-aware fusion exists for detection with learned implicit quality; explainable abstention
exists for single-sensor EO. We combine the two for the coordinator's setting: an explicit
reliability gate over optical and SAR, tested under a seeded grid of shift / speckle / missing /
wrong-tile / cloud corruptions, and building-level calibrated abstention with a reason label
whose accuracy we can measure.
