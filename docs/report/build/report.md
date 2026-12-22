# Which sensor to trust, and when to send a field team: reliability-gated optical–SAR fusion for earthquake damage mapping (BRIGHT, Türkiye 2023)

<div class="meta">
Ismail Uçuran (26587009) · YZM5110 Multimodal Learning, Practical Project · December 2026<br>
Code and results: <b>https://github.com/ismailucrn/yzm5110-practical</b> (tag <code>v1.0-submission</code>)<br>
Every number in this report is generated from <code>results/*/</code> JSON files by <code>scripts/build_report.py</code>.
</div>

> **Summary.** We map building damage after the 6 February 2023 Kahramanmaraş earthquakes from a pre-event
> optical image and a post-event SAR image, with building footprints known. A two-branch UNet gives each sensor
> its own encoder (ResNet-34 for optical, EfficientNet-B2 for single-channel SAR) and fuses them with per-tile
> weights from a small *reliability gate* fed with cheap quality signals. On the test
> split the full model matches the early-fusion baseline on clean data (0.443 vs
> 0.440 mIoU) and is more robust over 14 corruptions (0.421 vs
> 0.369), but the robustness comes from corruption **augmentation**: an ungated two-branch model
> trained the same way does as well or slightly better (0.432, within the seed spread). What the supervised gate adds is
> *interpretability*: it moves to optical when SAR is missing (w<sub>opt</sub> = 0.95) and
> to SAR when optical is missing (0.09). The same explicit quality signals that drive
> the gate give a **reason** for every building that the calibrated model sends to a field team. Flagging the 20 % least confident buildings catches
> 78% of the destroyed buildings the model got wrong (random: 20 %).
> With a ResNet-34 SAR branch (our earlier main model, 0.441 / 0.422), a 3-seed ensemble raised both scores by about two points (0.465 / 0.443),
> equally with or without the gate, and training 3× longer gave a similar gain at no extra inference cost
> (0.458 / 0.441); combining both gives 0.475 / 0.459.
> A learned abstention score that also reads the quality signals turns the destroyed-class AURC from worse than
> random into clearly better (§6). A SAR-preserving gate target, an optical fallback and a building-level loss did not help (§5.6).
> Treating SAR with its own representation (§5.7): the two branches learn clearly different features (CKA
> 0.17 at the deepest scale vs 0.71 between seeds of one branch); the SAR-specific
> encoder of the main model is 32 M instead of 46 M parameters at equal accuracy; a speckle-aware SAR input pipeline did **not** help on this pre-filtered
> SAR; and a label-aware cross-modal loss learns embeddings that agree on intact (0.88) and disagree on
> destroyed buildings (0.27), a readable damage cue, without raising mIoU.

## 1. Problem and user

**User.** A search-and-rescue coordinator in the first 24–72 hours after an earthquake, who must decide which
blocks to send teams to. Footprints are known from OSM or the cadastre, so the task is *damage
classification inside known footprints* (intact / damaged / destroyed), the setting of BRIGHT Table 7 [1].

**Why two modalities.** Optical imagery is rarely usable right after an event (clouds, night), so the
post-event image is SAR, which sees through both. SAR is the only evidence of damage, but it is single-channel,
speckled and hard to read without context. The pre-event optical image shows what the building looked like;
it cannot show damage. With footprints given, part of the optical contribution is already in the input, and
BRIGHT reports only a small optical gain in this setting [1]. We therefore treat **SAR-only** as the main
unimodal competitor and report honestly where optical does not help.

**Why this is multimodal (course definition).** The course calls two sources different modalities when their
structure, noise, sampling process or semantic role require meaningfully different representation or evaluation
decisions. Pre-event optical and post-event SAR differ on all four, and each difference changed a design decision:

| Criterion | Pre-event optical (Maxar) | Post-event SAR (Capella / Umbra) | Decision it forced |
|---|---|---|---|
| Structure | 3 channels, reflected colour and texture | 1 channel, backscatter amplitude, side-looking geometry (layover, shadow) | separate encoders and input normalisation (ImageNet statistics vs. training-set SAR statistics); its own encoder (EfficientNet-B2 for SAR, §4); a speckle-aware SAR input variant (§5.7) |
| Noise | clouds, haze, outdated scene | multiplicative speckle, misregistration | modality-specific corruptions and quality signals (ENL for speckle, edge alignment for shift, cloud and wrong-tile tests for optical) |
| Sampling | passive sensor, daylight, other date | active microwave, day/night, through clouds | each input can be missing independently: missing-input flags, modality dropout, a gate that re-weights per tile |
| Semantic role | *what was there*: building shape and type | *what happened*: the only post-event evidence of damage | unimodal baselines for both, abstention that reads which sensor failed |

The roles are visible in the results (test, per-class IoU, mean over seeds where available). Without SAR the full
model's *destroyed* IoU falls from 0.27 to 0.11;
without optical it falls only to 0.22. Alone, SAR finds destroyed buildings
better (0.22) and optical finds *damaged* ones slightly better (0.16 vs
0.11, probably a building-type prior, since optical cannot see the damage itself); fused, the destroyed IoU
(0.27) is above either sensor alone. In the setting of RGB vs. depth that the course mentions as a
borderline case, two channels of one observation could be stacked; here they are two observations from different
sensors and dates, which is why each can break independently. On clean data, stacking them (early fusion,
0.440) is as good as separate encoders (0.443); the separate representation pays off only
when an input degrades (corrupted mean 0.369 vs 0.421; with the same augmentation
early fusion reaches 0.420 clean / 0.413 corrupted, one seed).

**What goes wrong in practice.** The two images come from different sensors and dates: SAR can be shifted
relative to the optical image, extra speckle appears in some acquisitions, one image can be missing, or the
optical tile can show the wrong place or an outdated scene. A model that silently trusts a broken input is
dangerous for a coordinator. Our goal is a model that (a) decides per tile how much to trust each sensor and
(b) says "send a field team" for buildings it is unsure about, with a reason.

**How usefulness is measured (success criteria, fixed before the final runs).** S1: clean mIoU of the full
model no more than 1 point below early fusion. S2: a consistent advantage on the mean of the corruption grid,
in every seed. S3: for the *destroyed* class, abstention clearly better than random (AURC). S4: lower
calibration error (ECE) under corruption. S5: the gate costs less than 10 % of inference time. Outcomes are
in §7.

## 2. Related work

**Dataset and benchmark.** BRIGHT [1] pairs pre-event Maxar optical images with post-event Capella/Umbra
SAR at 0.3–1 m for 14 disasters; it is the data of the 2025 IEEE GRSS Data Fusion Contest. Its baselines
reach 65–68 mIoU over all events (4 classes, background included), 49–53 on Türkiye alone. The
2026 BRIGHT challenge report [2] moves to instance level, uses pre-registered pairs and does not study
misalignment, missing inputs or uncertainty; its runner-up points to calibration of the *damaged* class as
the bottleneck. **Optical–SAR damage fusion.** ADSFNet [3] adds difference attention and state-space blocks and
optimises clean accuracy on BRIGHT; Russo et al. [4] compare early, middle and late fusion with footprints as a
prior and find middle fusion best, which matches our two-branch design. **Quality-aware fusion.** QDFNet [5]
learns implicit reliability scores for optical–SAR detection under missing modalities. We instead use
*explicit* signals (alignment, speckle, missing flags), which is what makes reasons possible.
**Abstention.** SHRUG-FM [6] lets single-sensor Earth-observation models abstain with explainable rules;
Soft Dice Confidence [7] decides per image for segmentation. We decide per building, explain with the fusion
gate's own signals, and *measure* whether the explanation is right by injecting known corruptions.
**Cross-modal representation learning.** CROMA [8] pre-trains radar and optical encoders jointly with a
contrastive loss between the two modalities plus masked reconstruction; DeCUR [9] splits each modality's
embedding into a *common* part, aligned across modalities, and a *unique* part, kept decorrelated. Both
assume that paired radar and optical images show the same scene at the same time, so their alignment
target is "always agree". In our setting the pairs are pre- and post-event: they *should* disagree exactly
where a building collapsed. We borrow DeCUR's common-embedding idea but make the alignment label-aware
(agree on intact buildings, disagree on damaged ones) and use it as an auxiliary loss on a small model, not as
large-scale pre-training, which our hardware does not allow.

### 2.1 Comparison with the nearest alternatives

| Approach | Inputs | Handles degraded inputs? | Says which sensor it trusts? | Abstains / explains? | Gap we address |
|---|---|---|---|---|---|
| BRIGHT baselines [1] (UNet, ChangeMamba, …) | pre optical + post SAR | no; pairs assumed registered | no (implicit fusion) | no | robustness and uncertainty untested |
| BRIGHT challenge 2026 [2] | pre optical + post SAR | no; pre-registered pairs | no | no; calibration named as bottleneck | calibration, abstention |
| ADSFNet [3] | pre optical + post SAR | no | attention weights, not reported per input quality | no | degraded inputs |
| Middle fusion, Russo et al. [4] | SAR + optical + footprints | partly ("modality configurations") | no | no | per-tile reliability |
| QDFNet [5] | optical + SAR (detection) | yes, missing modality | implicit learned quality | no | explicit, readable signals; damage task |
| CROMA [8] | Sentinel-1 radar + Sentinel-2 optical, same date | no | no (joint representation) | no | pairs disagree after a disaster; damage task |
| DeCUR [9] | two modalities incl. SAR–optical, same date | no | no | no | common part must *not* align on damaged buildings |
| SHRUG-FM [6] | single sensor | OOD inputs | n/a (one sensor) | yes, rule-based reasons | two-sensor fusion; reasons checked against known faults |
| **This work** | pre optical + post SAR + footprints | **yes: shift, speckle, missing, wrong tile, clouds** | **yes: per-tile w<sub>opt</sub>, w<sub>sar</sub>** | **yes: calibrated per building, with a reason and a block order** | — |

### 2.2 Novelty statement

- **What is unsolved in the alternatives?** Optical–SAR damage models are trained and tested on registered,
  complete pairs; none reports what happens when one input is shifted, noisy, missing or from the wrong scene,
  and none tells the user when not to trust a prediction.
- **What do we add?** A reliability gate on explicit quality signals that sets per-tile modality weights, and
  calibrated building-level abstention ("send a field team") with a reason derived from the same signals,
  plus a block visiting order for the coordinator. We also change how the two modalities are represented and
  how they interact: SAR goes through its own speckle-aware input pipeline (§4), and a label-aware
  cross-modal loss aligns the two branches only where the scene has not changed.
- **Why does this need two modalities?** SAR is the only post-event evidence but is speckled and fails in
  some acquisitions; optical gives the pre-event context but no damage. Deciding *which* to trust, and saying
  so, only exists when two sensors can disagree or fail independently.
- **Which experiment tests it?** The unimodal comparison (I10) measures what each sensor contributes; the
  ablation (I11) separates gate, gate supervision and augmentation; the corruption grid (I12) tests
  robustness; the reason-agreement analysis (§6) checks whether the explanations are right. The SAR pipeline
  and the cross-modal loss are tested as added rows against the same full model, with 3 seeds each, on the
  clean test set and the grid (§5.7), and the learned cross-modal similarity is read per damage class.

## 3. Data

We use the Türkiye 2023 subset of BRIGHT: 1,114 tiles of 1024 × 1024 px at 0.3–0.35 m, split with BRIGHT's
`standard_ML` lists into 777 / 113 / 224 train / val / test tiles (`data/splits/`). Labels: 0 background,
1 intact, 2 damaged, 3 destroyed. Damaged + destroyed buildings are only about 6 % of the buildings, a strong
class imbalance. SAR is delivered as uint8; it is normalised with train-set statistics only. The footprint
mask (label > 0) is an extra input channel. Training uses random 512 crops with flips and rotations;
evaluation uses full tiles. Buildings are the connected components of each damage class; a building's
probability is the mean of its pixels. Licences: optical and labels CC-BY-NC-4.0, SAR CC-BY-4.0; no imagery is
in the repository.

**Per-modality preparation and representation.**

| | Pre-event optical | Post-event SAR | Footprints |
|---|---|---|---|
| Source | Maxar Open Data, before 6 Feb 2023 | Capella Space / Umbra, after the event (BRIGHT) | BRIGHT labels (label > 0); in deployment OSM or cadastre |
| As delivered | RGB GeoTIFF, uint8, 0.3–0.35 m, co-registered by BRIGHT | 1 band, uint8, resampled to the optical grid by BRIGHT | raster mask on the same grid |
| Preparation | ImageNet mean/std | train-set mean/std (46.4 / 39.1); optional speckle-aware channels: log amplitude, Lee filter, local coefficient of variation, ratio-of-averages edges (§4) | none |
| Representation | ResNet-34 (ImageNet), 3 + 1 channels | EfficientNet-B2 (ImageNet), 1 + 1 channels; variants with ResNet-34 and with 5 SAR channels (§5.7) | extra channel to both encoders |
| Role | what was there: building shape, type, surroundings | what happened: the only damage evidence | where to classify |
| Quality signals | missing flag, cloud/conflict via edge correlation | ENL (speckle), missing flag, shift via edge correlation | — |

**Training vs. deployment inputs.** At deployment the system needs only the pre-event optical tile, the
post-event SAR tile and building footprints. Training additionally uses the damage labels (segmentation loss,
cross-modal loss) and the *known* synthetic corruptions (gate supervision); validation labels fix the
temperature, the abstention threshold, the reason thresholds and the learned doubt score (§6). Two gaps
remain. (i) BRIGHT footprints come from the label masks, so they are exact; OSM or cadastre outlines can be
outdated or shifted, which our evaluation does not test. (ii) BRIGHT's pairs are already co-registered; real
registration errors are only simulated by our shift corruption.

**Access and ethics.** BRIGHT is openly available (Zenodo 14619797; Hugging Face mirror `Kullervo/BRIGHT`,
downloaded at a pinned revision) for non-commercial research. The imagery shows private buildings at
sub-metre resolution, but only damage labels are used and no person is identifiable. The main ethical risk
is in use: a wrong *intact* label can delay rescue, so the system is designed as decision *support* — it never
removes a building from consideration, it orders blocks and flags uncertain buildings for a human field check,
and the final dispatch decision stays with the coordinator. The model is trained on one event and one region;
it must not be deployed elsewhere without validation, and its failure modes (§6, §7) should be shown to users.

## 4. Method

**Baseline (I9).** Early fusion — BRIGHT's own UNet baseline [1] adapted to the footprint setting: optical (3)
+ SAR (1) + footprint (1) channels into one ImageNet-pretrained ResNet-34 UNet (`segmentation_models_pytorch`), loss cross-entropy + Lovász (as in BRIGHT), with
inverse-square-root class weights (added in the final round after the *damaged* class collapsed to IoU 0 in
earlier augmented runs).

**Two-branch fusion.** Each modality has its own encoder (each also sees the footprint): ResNet-34 for the
RGB optical image and EfficientNet-B2 for the single-channel SAR image, both ImageNet-pretrained. A 1 × 1
convolution with BatchNorm maps the SAR features at each of the five scales to the optical widths; there the
features are fused as F = w<sub>opt</sub> · F<sub>opt</sub> + w<sub>sar</sub> · F<sub>sar</sub> and passed to
one shared decoder. The ungated ablation fixes w = (0.5, 0.5).

*Why a different encoder for SAR.* The study was first run with ResNet-34 for both branches; the ablation rows
marked "R34 SAR" come from that phase. A sensor that delivers one channel of backscatter does not need an
encoder sized for colour photographs: EfficientNet-B2 has depthwise convolutions and squeeze-and-excitation
channel attention and about a third of ResNet-34's backbone parameters, which suits a single, textured,
noisy channel and makes the two branches different by construction. In our measurements (§5.7) it gives the
same accuracy with 32.4 M instead of 45.8 M parameters, and the SAR branch carries
more on its own when optical is missing. On validation it is not better than the ResNet-34 version
(0.449 vs 0.453 clean), so the switch is a design choice for modality-specific
representation, not a model selected on its test score; both versions are reported throughout.

![Architecture. Each modality has its own input pipeline and encoder (both also see the footprint mask); SAR can get speckle-aware channels and its own encoder architecture, and a training-only cross-modal loss links the two branches. The gate
turns six quality signals and pooled deepest features into per-tile weights that fuse the encoders at every
scale; one decoder predicts damage per pixel, which is averaged per building, temperature-scaled and either
accepted or sent to a field team with a reason.](figures/architecture.png)

**SAR-specific input pipeline.** SAR is a coherent measurement with *multiplicative* speckle: the local
standard deviation grows with the backscatter, so difference-based image operators designed for optical images
respond to bright areas rather than to structure. In the `sar` variants the SAR branch therefore receives,
besides the normalised amplitude, four channels computed inside the model from the (possibly corrupted) input
over 7 × 7 windows: log amplitude (multiplicative → additive noise), a Lee-filtered amplitude [10] whose noise
level is estimated per tile from its most homogeneous windows, the local coefficient of variation (texture;
rubble is rough), and the ratio-of-averages edge strength [11], a constant-false-alarm edge detector for
speckled images. A BatchNorm without affine parameters standardises them with training statistics. The optical
branch keeps RGB with ImageNet statistics. These channels are fixed, not learned.

**Label-aware cross-modal alignment.** In the `xm` variant, small heads (two 1 × 1 convolutions) map each
branch's scale-4 features to a 128-d *common* embedding. On clean training samples a loss
(weight 0.2) pulls the optical and SAR embeddings together inside intact footprints (1 − cos) and pushes them
below cos = 0.3 inside damaged and destroyed footprints. The heads are used only for this loss and for
analysis; prediction still goes through the fused encoder features.

**Reliability gate.** Six cheap signals per tile: edge-map normalised cross-correlation between optical and
SAR at zero shift, its peak over shifts up to 16 px and the peak's offset (alignment); the log equivalent
number of looks of SAR in homogeneous windows (speckle); and two missing-input flags. They are concatenated
with 32-d projections of both encoders' pooled deepest features and mapped by a two-layer MLP and softmax to
(w<sub>opt</sub>, w<sub>sar</sub>). The last layer starts at zero, so training starts from the ungated model.
Its cost is 2.7 ms per tile, 3.8% of the full model's time.

**Corruption augmentation and gate supervision.** During training, half of the samples get exactly one
corruption: SAR shift 0–16 px, gamma speckle, SAR or optical dropped, optical replaced by another tile, or
optical cloud patches. The *same* augmentation is used for the ungated model so that gains can be attributed.
Because we know which corruption was applied, we can also derive a target weight (e.g. SAR missing → trust
optical) and add a small soft cross-entropy on the gate output (weight 0.2); the ablation without it is
"gated, no gate supervision".

**Calibration and abstention.** A temperature is fitted on clean **validation** buildings (NLL) and applied
unchanged to every test condition. A building is *sent to a field team* when its calibrated top probability is
below the threshold that gives 80 % coverage on clean validation. Each flagged building gets a reason from its
tile's signals, with thresholds set at the 5 % tails of clean validation tiles: SAR missing → optical missing →
misalignment (peak offset high and zero-shift correlation low) → high speckle → optical conflict (low
correlation at any shift) → otherwise "model uncertain". Buildings are also aggregated into 256 px blocks,
ranked by Σ P(destroyed) × area, to give the coordinator a visiting order.

**What is fixed and what learns.** Learned: both encoders (fine-tuned from ImageNet), the 1 × 1
projections of a heterogeneous SAR encoder, the gate MLP, the shared decoder and, in `xm`, the common-embedding
heads. Fixed: the SAR feature maps and quality signals (hand-designed), and the post-hoc parts fitted on
validation (temperature, abstention threshold, reason thresholds, doubt score). Information is *aligned*
only by BRIGHT's co-registration (we measure, not correct, misalignment) and, in `xm`, in the common
embedding; it is *combined* at all five encoder scales by the gate's weighted sum.

**Training.** AdamW, cosine schedule with warm-up, AMP, ~5,000 iterations, batch 8, on Kaggle T4 GPUs.
Three seeds for the key models (both versions of the full model and of the ungated two-branch model, early
fusion), one for the other ablation rows. All configs are in `configs/final/`.

**Corruption grid (I12).** Applied at test time only, with a fixed seed so every model sees identical
inputs: SAR shift 2/4/8/16 px; speckle L = 8/4/2/1; optical missing; optical from another tile; SAR missing;
optical clouds 10/30/50 %. Fourteen conditions plus clean.

## 5. Results

### 5.1 Clean performance, unimodal models and ablations (I9–I11)

Test split, pixel mIoU over the three damage classes inside footprints (background excluded, so the numbers
are lower than BRIGHT's 4-class mIoU), building-level macro F1, and the mean over the 14 corrupted conditions.
Mean ± standard deviation over seeds where 3 seeds were run.

| Model | seeds | clean mIoU | intact | damaged | destroyed | building F1 | corrupted mean mIoU | params (M) | train min |
|---|---|---|---|---|---|---|---|---|---|
| Early fusion (I9) | 3 | 0.440 ± 0.001 | 0.914 | 0.159 | 0.248 | 0.512 | 0.369 ± 0.008 | 24.4 | 35 |
| SAR only | 1 | 0.413 | 0.906 | 0.112 | 0.220 | 0.497 | 0.389 | 24.4 | 36 |
| Optical only | 1 | 0.395 | 0.893 | 0.157 | 0.135 | 0.453 | 0.378 | 24.4 | 34 |
| Two-branch, fixed 0.5 (R34 SAR) | 1 | 0.448 | 0.905 | 0.164 | 0.274 | 0.520 | 0.398 | 45.7 | 37 |
| Gated, no aug (R34 SAR) | 1 | 0.452 | 0.911 | 0.167 | 0.276 | 0.523 | 0.412 | 45.8 | 37 |
| Early fusion + aug | 1 | 0.420 | 0.918 | 0.125 | 0.217 | 0.496 | 0.413 | 24.4 | 36 |
| Two-branch fixed 0.5 + aug (R34 SAR) | 3 | 0.441 ± 0.007 | 0.916 | 0.141 | 0.266 | 0.514 | 0.423 ± 0.004 | 45.7 | 40 |
| Gated + aug, no gate sup. (R34 SAR) | 3 | 0.440 ± 0.009 | 0.920 | 0.151 | 0.251 | 0.516 | 0.425 ± 0.005 | 45.8 | 41 |
| Full design, R34 SAR (previous main) | 3 | 0.441 ± 0.008 | 0.916 | 0.148 | 0.260 | 0.521 | 0.422 ± 0.004 | 45.8 | 42 |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 3 | 0.445 ± 0.011 | 0.909 | 0.137 | 0.291 | 0.520 | 0.432 ± 0.007 | 32.4 | 46 |
| **Full: gated + aug + gate sup. (EffNet-B2 SAR)** | 3 | 0.443 ± 0.002 | 0.899 | 0.156 | 0.275 | 0.521 | 0.421 ± 0.005 | 32.4 | 48 |

**Unimodal (I10).** SAR alone (0.413) is clearly better than optical alone
(0.395), and the early-fusion baseline adds 0.440 − 0.413
on top of SAR only. Optical alone can only learn a prior from building appearance, which is visible in its
low *destroyed* IoU (0.135). This agrees with BRIGHT's finding that with known
footprints the optical gain is small. For every model the *damaged* class is the weak point (IoU
0.156 for the full model): with ~3 % of buildings and a visual signature between intact and
destroyed, a coordinator should read "damaged" as "uncertain, check" rather than as a reliable label.

**Ablation (I11).** The ablation chain was run with ResNet-34 for SAR. Without augmentation, separate encoders may help a little (two-branch
0.448, gated 0.452), but these rows have one seed each and the gap is
close to the seed spread of the 3-seed rows, so we do not claim it. With augmentation, the three
two-branch variants are within one standard deviation of each other on both clean and corrupted data
(two-branch 0.423 ± 0.004, gated without supervision
0.425 ± 0.005, full 0.422 ± 0.004). With the
EfficientNet-B2 SAR branch the picture is the same: full 0.421 ± 0.005, ungated
0.432 ± 0.007.
**The gate does not improve the score; augmentation does.** Augmenting the early-fusion model costs clean
accuracy (0.420) — the second encoder seems to be what lets a model absorb the
corruptions without losing clean performance.

### 5.2 Robustness to missing, noisy and conflicting inputs (I12)

| Model | clean | sar_shift_16 | sar_speckle_L1 | sar_missing | optical_missing | optical_swap | optical_cloud_50 |
|---|---|---|---|---|---|---|---|
| Early fusion (I9) | 0.440 | 0.436 | 0.318 | 0.333 | 0.275 | 0.360 | 0.288 |
| SAR only | 0.413 | 0.414 | 0.314 | 0.319 | 0.413 | 0.413 | 0.413 |
| Optical only | 0.395 | 0.395 | 0.395 | 0.395 | 0.308 | 0.314 | 0.342 |
| Two-branch, fixed 0.5 (R34 SAR) | 0.448 | 0.437 | 0.341 | 0.367 | 0.337 | 0.377 | 0.373 |
| Gated, no aug (R34 SAR) | 0.452 | 0.441 | 0.357 | 0.376 | 0.370 | 0.387 | 0.415 |
| Early fusion + aug | 0.420 | 0.415 | 0.410 | 0.375 | 0.414 | 0.391 | 0.401 |
| Two-branch fixed 0.5 + aug (R34 SAR) | 0.441 | 0.438 | 0.414 | 0.377 | 0.394 | 0.402 | 0.416 |
| Gated + aug, no gate sup. (R34 SAR) | 0.440 | 0.436 | 0.413 | 0.383 | 0.403 | 0.410 | 0.417 |
| Full design, R34 SAR (previous main) | 0.441 | 0.436 | 0.394 | 0.370 | 0.399 | 0.401 | 0.426 |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 0.445 | 0.440 | 0.394 | 0.362 | 0.426 | 0.436 | 0.437 |
| **Full: gated + aug + gate sup. (EffNet-B2 SAR)** | 0.443 | 0.436 | 0.409 | 0.364 | 0.407 | 0.411 | 0.417 |

![Pixel mIoU under increasing SAR shift and speckle (test, mean over seeds).](figures/robustness_test.png)

Three observations. (i) **SAR shifts up to 16 px barely matter** for any model (early fusion
0.436 at 16 px): at 0.3 m, 16 px is ~5 m, and per-building averaging absorbs it.
(ii) **Speckle and missing optical break the non-augmented models**: under speckle L = 1 early fusion drops to
0.318 while the augmented two-branch models keep 0.394 (ungated) and 0.409 (full model).
With the ResNet-34 SAR branch, gate supervision cost something here (full 0.394 vs unsupervised gate
0.413): the target pushes weight to optical, which carries less damage
information than noisy SAR. With EfficientNet-B2 the supervised gate is not behind the ungated model under speckle. (iii) **With SAR missing every fused model is worse than optical only**
(full 0.364 vs 0.395); a dedicated optical fallback would
be the better engineering choice for that case, and the abstention below is the safety net.

### 5.3 What the gate learned

| Model | clean | sar_shift_16 | sar_speckle_L1 | sar_missing | optical_missing | optical_swap | optical_cloud_50 |
|---|---|---|---|---|---|---|---|
| Gated, no aug (R34 SAR) | 0.51 | 0.51 | 0.52 | 0.51 | 0.51 | 0.51 | 0.50 |
| Gated + aug, no gate sup. (R34 SAR) | 0.40 | 0.40 | 0.44 | 0.48 | 0.40 | 0.40 | 0.40 |
| Full design, R34 SAR (previous main) | 0.48 | 0.50 | 0.73 | 0.91 | 0.08 | 0.15 | 0.44 |
| **Full: gated + aug + gate sup. (EffNet-B2 SAR)** | 0.45 | 0.45 | 0.75 | 0.95 | 0.09 | 0.16 | 0.41 |

![Mean optical weight per test condition.](figures/gate_weights_test.png)

Without supervision (run with the ResNet-34 SAR branch only) the gate's weights barely move between conditions (table above): end-to-end training alone
does not make it react to input quality, even with corruption augmentation. With the weak supervision derived
from the known corruption, it reacts as intended and stays near 0.5 on clean data. The abstention reasons
(§6) are computed from the same quality signals, not from the gate weights, so they work for every model.

### 5.4 Calibration and abstention

| Model | T | ECE raw | ECE cal | AURC | missed destroyed caught @20% (max-prob) | @20% (triage) |
|---|---|---|---|---|---|---|
| Early fusion (I9) | 0.80 | 0.044 | 0.022 | 0.0107 | 0.76 | 0.76 |
| SAR only | 0.79 | 0.049 | 0.022 | 0.0104 | 0.76 | 0.75 |
| Optical only | 0.82 | 0.030 | 0.010 | 0.0133 | 0.69 | 0.68 |
| Two-branch, fixed 0.5 (R34 SAR) | 0.86 | 0.032 | 0.016 | 0.0111 | 0.72 | 0.80 |
| Gated, no aug (R34 SAR) | 0.83 | 0.032 | 0.016 | 0.0110 | 0.70 | 0.75 |
| Early fusion + aug | 0.73 | 0.047 | 0.015 | 0.0101 | 0.67 | 0.67 |
| Two-branch fixed 0.5 + aug (R34 SAR) | 0.77 | 0.039 | 0.012 | 0.0098 | 0.75 | 0.77 |
| Gated + aug, no gate sup. (R34 SAR) | 0.78 | 0.039 | 0.014 | 0.0096 | 0.77 | 0.79 |
| Full design, R34 SAR (previous main) | 0.78 | 0.033 | 0.010 | 0.0098 | 0.78 | 0.78 |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 0.78 | 0.056 | 0.031 | 0.0103 | 0.73 | 0.71 |
| **Full: gated + aug + gate sup. (EffNet-B2 SAR)** | 0.75 | 0.057 | 0.028 | 0.0101 | 0.78 | 0.77 |

Random flagging of 20 % of buildings catches 0.20 of the missed destroyed buildings in expectation.

Temperature scaling (fitted on clean val) brings the full model's clean ECE to 0.028; over
the 14 corrupted test conditions its ECE stays at 0.024–0.044, against
0.020–0.091 for early fusion. The planned criterion on the
destroyed-class risk–coverage curve fails: AURC restricted to destroyed buildings is *worse* than random
abstention (0.765 vs 0.625), because many destroyed buildings
are predicted *intact* with high confidence. The more useful question for a coordinator is different — of the
destroyed buildings the model gets wrong, how many end up in the field-team list? Flagging 10 / 20 / 30 % of
buildings catches 58% / 78% /
86% of them (random flagging: 10 / 20 / 30 %).

![Share of misclassified destroyed buildings that are flagged, by flagging budget (test, clean).](figures/triage_test.png)

Abstention itself is not a multimodal effect: SAR only catches 76% at the same
20 % budget and early fusion 76%. What fusion adds to abstention is
(a) calibration that survives corrupted inputs (ECE above) and (b) reasons that need both sensors — a missing
or conflicting optical tile can only be detected when there is an optical input to check against SAR.

### 5.5 Cost (I13)

| Model | params (M) | ms / 1024² tile (T4, AMP) | peak memory (MB) | gate share |
|---|---|---|---|---|
| Early fusion (I9) | 24.4 | 43 | 576 | – |
| SAR only | 24.4 | 40 | 563 | – |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 32.4 | 68 | 728 | – |
| **Full: gated + aug + gate sup. (EffNet-B2 SAR)** | 32.4 | 71 | 775 | 3.8 % |
| R34 SAR + speckle-aware SAR input | 45.8 | 68 | 876 | 3.7 % |
| R34 SAR + SAR input + cross-modal loss | 46.0 | 68 | 879 | 3.8 % |
| Full design, R34 SAR (previous main) | 45.8 | 64 | 862 | 4.1 % |
| Two-branch fixed 0.5 + aug (R34 SAR) | 45.7 | 60 | 805 | – |

The full model costs more parameters, time and memory than early fusion because of the second encoder, but
with EfficientNet-B2 for SAR it is 32.4 M instead of 45.8 M parameters (slightly slower,
71 vs 64 ms); the gate itself is 3.8% of the time. At 71 ms per
1024 × 1024 tile on a T4, the 224 test tiles take well under a minute, far inside the 24–72 h window.

### 5.6 Extra methods (added after the main study)

These additions were run while the full model still used ResNet-34 for SAR, so each is compared with that
version ("R34 SAR" rows). After the main results we tried these additions that need no new model design: test-time flip averaging (TTA),
a 3-seed ensemble (mean of the three seeds' probabilities), an **optical fallback** that hands a tile to the
optical-only model when the SAR missing flag fires, a gate target that does **not** push weight to optical under
SAR speckle or shift ("evidence" target: only missing inputs and optical corruptions are supervised, 3 seeds),
15,000 instead of 5,000 training iterations (3 seeds), a **building-level loss** (cross-entropy on the
footprint-averaged probabilities, the quantity every decision is made from; weight 0.5, 15k iterations) and
3-seed ensembles of the long-trained models. Temperature and threshold are fitted on clean val as before.

| Method | seeds | clean mIoU | mean of 14 corruptions | SAR missing | speckle L=1 | ECE (corr.) | AURC destroyed | caught @20 % | IoU damaged / destroyed | missed destroyed (sum) |
|---|---|---|---|---|---|---|---|---|---|---|
| Optical only (reference) | 1 | 0.395 | 0.378 | 0.395 | 0.395 | 0.015 | 0.799 | 0.69 | 0.16 / 0.14 | – |
| Two-branch + aug, EffNet-B2 SAR (reference) | 3 | 0.445 | 0.432 | 0.362 | 0.394 | 0.033 | 0.703 | 0.73 | 0.14 / 0.29 | 364 |
| **Full model, EffNet-B2 SAR (reference)** | 3 | 0.443 | 0.421 | 0.364 | 0.409 | 0.031 | 0.765 | 0.78 | 0.16 / 0.27 | 332 |
| Two-branch + aug, R34 SAR (reference for R34 rows) | 3 | 0.441 | 0.423 | 0.377 | 0.414 | 0.018 | 0.730 | 0.75 | 0.14 / 0.27 | 352 |
| Full design, R34 SAR (reference for R34 rows) | 3 | 0.441 | 0.422 | 0.370 | 0.394 | 0.015 | 0.766 | 0.78 | 0.15 / 0.26 | 337 |
| Full + flip TTA (R34 SAR) | 1 | 0.454 | 0.435 | 0.380 | 0.418 | 0.015 | 0.668 | 0.77 | 0.17 / 0.27 | 310 |
| Full, 3-seed ensemble (R34 SAR) | 3 combined | 0.465 | 0.443 | 0.390 | 0.417 | 0.015 | 0.796 | 0.79 | 0.17 / 0.30 | 296 |
| Two-branch + aug, 3-seed ensemble (R34 SAR) | 3 combined | 0.463 | 0.446 | 0.389 | 0.436 | 0.019 | 0.699 | 0.77 | 0.16 / 0.30 | 304 |
| Full + optical fallback (R34 SAR) | 1 | 0.433 | 0.418 | 0.395 | 0.402 | 0.017 | 0.755 | 0.77 | 0.15 / 0.25 | 338 |
| Full, 3-seed ensemble + optical fallback (R34 SAR) | 3 combined | 0.465 | 0.444 | 0.395 | 0.417 | 0.015 | 0.796 | 0.79 | 0.17 / 0.30 | 313 |
| Full, evidence gate target (R34 SAR) | 3 | 0.439 | 0.421 | 0.358 | 0.410 | 0.018 | 0.816 | 0.76 | 0.14 / 0.26 | 347 |
| Full, 15k iterations (R34 SAR) | 3 | 0.458 | 0.441 | 0.380 | 0.421 | 0.015 | 0.767 | 0.80 | 0.17 / 0.27 | 330 |
| Two-branch + aug, 15k iterations (R34 SAR) | 3 | 0.456 | 0.438 | 0.380 | 0.403 | 0.014 | 0.797 | 0.78 | 0.15 / 0.28 | 351 |
| Full, 15k + building loss (R34 SAR) | 3 | 0.461 | 0.443 | 0.384 | 0.419 | 0.010 | 0.715 | 0.80 | 0.18 / 0.27 | 309 |
| Two-branch + aug, 15k + building loss (R34 SAR) | 1 | 0.457 | 0.440 | 0.382 | 0.437 | 0.017 | 0.660 | 0.77 | 0.16 / 0.28 | 271 |
| Full, 15k, 3-seed ensemble (R34 SAR) | 3 combined | 0.475 | 0.459 | 0.393 | 0.448 | 0.013 | 0.749 | 0.83 | 0.19 / 0.29 | 273 |
| Two-branch + aug, 15k, 3-seed ensemble (R34 SAR) | 3 combined | 0.468 | 0.454 | 0.383 | 0.429 | 0.014 | 0.829 | 0.80 | 0.16 / 0.30 | 296 |
| R34 SAR + speckle-aware SAR input | 3 | 0.431 | 0.405 | 0.372 | 0.378 | 0.027 | 0.786 | 0.73 | 0.13 / 0.25 | 336 |
| R34 SAR + SAR input + cross-modal loss | 3 | 0.435 | 0.412 | 0.373 | 0.381 | 0.024 | 0.804 | 0.73 | 0.15 / 0.25 | 355 |

The last column is the number of destroyed buildings accepted as intact without a flag, summed over the six
error-analysis conditions (mean over seeds where there are three).

- **Ensembles help the most, but not because of the gate.** The 3-seed ensemble raises clean / corrupted mIoU
  to 0.465 / 0.443 (gated) and 0.463 / 0.446
  (ungated), and lowers missed destroyed buildings (296 and 304
  vs 337 and 352 for single models). Gated and ungated ensembles are
  equal, so the gain comes from averaging. It costs three forward passes, and since it uses all seeds there is
  no seed spread to report.
- **Flip TTA** gives a similar but smaller gain for one model (seed 0: 0.433 → 0.454 clean,
  0.416 → 0.435 corrupted), also at three forward passes.
- **The optical fallback fixes the pixel score but not the coordinator's problem.** With SAR missing, mIoU rises to
  0.395, equal to optical only, but destroyed buildings accepted as intact rise too
  (SAR missing: 91 vs 85 for the same seed; ensemble
  86 vs 69). The optical-only model is
  confidently wrong about damage it cannot see, so it sends fewer buildings to a field team (coverage
  0.85 vs 0.81). We do not
  recommend it as a safety improvement.
- **The evidence gate target does what it was designed to do** — under speckle L = 1 the optical weight is
  0.41 instead of 0.73, and speckle mIoU rises from
  0.394 to 0.410 (seed ranges overlap) — but the overall
  score does not change (0.439 / 0.421), SAR-missing mIoU drops slightly
  (0.358) and missed destroyed buildings do not fall (347). A negative result.
- **Longer training is a real gain** (3 seeds each): 15,000 iterations raise the full model to
  0.458 ± 0.005 clean and 0.441 ± 0.004 corrupted
  (5,000 iterations: 0.441 / 0.422) and the ungated model to 0.456 /
  0.438; even the worst long seed (0.434 corrupted) beats the short-run mean.
  The best validation checkpoints came at iterations 6,500 / 9,000 / 10,500 (full) and 7,000 / 8,500 / 10,000
  (ungated), so the 5,000-iteration budget of the main study was too short. Gated and ungated models stay within one
  standard deviation of each other, so the conclusion about the gate does not change. A single long-trained model
  comes close to the 5,000-iteration ensemble at a third of its inference cost. The building-level error analysis
  (§6) was not repeated for these models.

- **The building-level loss has no clear effect.** On test it moves the long full model to
  0.461 / 0.443 and damaged / destroyed IoU to
  0.18 / 0.27 (without: 0.17 /
  0.27), and missed destroyed buildings to 309 (without:
  330), but the seeds overlap and on validation it is worse (0.471 vs
  0.481 clean), so a validation-based choice would not keep it. *Damaged* stays the weakest class.
- **Ensembling the long-trained models gives the best numbers of the study**: 0.475 clean and
  0.459 corrupted for the gated ensemble (0.468 / 0.454
  ungated), with the fewest destroyed buildings accepted as intact (273).

**Which one would we deploy?** Chosen on validation, as for every other decision. Mean over the corruptions on
val: gated long ensemble 0.487, ungated long ensemble 0.480, long-trained
single models 0.460 (gated) to 0.462 (ungated with building loss). Validation and test agree: the gated long ensemble is the most
accurate system we have, at three times the inference cost of one model (about 64 ms × 3 per tile on a T4,
under a minute for the 224 test tiles). If one model must suffice, the long-trained one is the choice. The gap
between the gated and ungated ensembles (0.459 vs 0.454 on test) is small and
comes from a single ensemble each, so it is not a claim that the gate adds accuracy.
The main tables above keep the single models, because those are the comparisons the study was designed for.
Longer training and ensembling were not repeated with the EfficientNet-B2 SAR branch (no GPU time left); we
expect them to add a similar amount, but have not measured it.

### 5.7 Modality-specific representation: does treating SAR differently help?

The study began with the same encoder for both sensors and a single normalised SAR channel. To test whether a
representation built for each sensor helps, we trained three variants of that model (3 seeds each, same
protocol): a different encoder for SAR (EfficientNet-B2, which became the main model), the speckle-aware SAR
input pipeline of §4, and that pipeline plus the label-aware cross-modal loss. The last two modify the
ResNet-34 SAR branch, so their reference is the "R34 SAR" row. "Missed destroyed" is the number of
destroyed buildings accepted as intact without a flag, summed over the six error-analysis conditions (§6).

| Model (3 seeds each) | clean | corrupted mean | SAR missing | speckle L = 1 | optical missing | destroyed IoU | missed destroyed | val clean / corr. |
|---|---|---|---|---|---|---|---|---|
| **Full model: EfficientNet-B2 SAR (main)** | 0.443 ± 0.002 | 0.421 ± 0.005 | 0.364 | 0.409 | 0.407 | 0.27 | 332 | 0.449 / 0.427 |
| Ungated, EfficientNet-B2 SAR | 0.445 ± 0.011 | 0.432 ± 0.007 | 0.362 | 0.394 | 0.426 | 0.29 | 364 | 0.439 / 0.433 |
| Full design, ResNet-34 SAR (previous main) | 0.441 ± 0.008 | 0.422 ± 0.004 | 0.370 | 0.394 | 0.399 | 0.26 | 337 | 0.453 / 0.433 |
| Ungated, ResNet-34 SAR | 0.441 ± 0.007 | 0.423 ± 0.004 | 0.377 | 0.414 | 0.394 | 0.27 | 352 | 0.449 / 0.434 |
| R34 SAR + speckle-aware SAR input (5 channels) | 0.431 ± 0.005 | 0.405 ± 0.008 | 0.372 | 0.378 | 0.365 | 0.25 | 336 | 0.448 / 0.417 |
| R34 SAR + SAR input + cross-modal loss | 0.435 ± 0.008 | 0.412 ± 0.003 | 0.373 | 0.381 | 0.370 | 0.25 | 355 | 0.444 / 0.422 |

**How processed is the SAR we receive?** We measured it on 40 training tiles. In 8 × 8 windows
the coefficient of variation of the most homogeneous decile has a median of 0.26
(0.36 per tile), well below the 0.52 of single-look amplitude; 11%
of the pixels are exactly 0 (no data or radar shadow) and almost none are saturated. The delivered 8-bit SAR
is therefore already multi-looked or filtered, so part of what a speckle-aware pipeline is meant to do has been
done before it reaches us.

- **A SAR-specific encoder: as accurate, smaller, and why it suits SAR.** EfficientNet-B2 for SAR gives
  0.443 / 0.421 (gated) and 0.445 / 0.432 (ungated), against
  0.441 / 0.422 and 0.441 / 0.423 with ResNet-34, with
  32.4 M instead of 45.8 M parameters but 71 ms instead of
  64 ms per tile on a T4 (depthwise convolutions are slower per parameter on GPUs).
  What we measured: its SAR branch carries more when optical is missing (0.407 vs
  0.399 gated, 0.426 vs 0.394
  ungated) and its destroyed IoU is higher (0.27 vs 0.26). Possible reasons, not
  tested separately: the smaller encoder over-fits less on 777 tiles of one channel, and squeeze-and-excitation
  lets it re-weight texture channels, which matters for speckled backscatter. The clean and corrupted differences
  are within the seed spread, and on validation the ResNet-34 version is slightly ahead, so we adopt it for
  modality-specific design and cost, not for a measured accuracy gain. Its calibration is somewhat worse
  (clean ECE 0.028 vs 0.010).
- **The speckle-aware input pipeline does not help; a negative result.** It lowers clean and corrupted mIoU
  (0.431 / 0.405), most under speckle and missing optical, and it is also lower on
  validation. Possible reasons are the pre-filtered input above (the hand-made channels repeat or
  amplify what is left of the noise) and that the ImageNet-pretrained first layer is spread over five unfamiliar
  channels. The physics argument for treating SAR differently stands, but on this data the network learns
  what it needs from the single amplitude channel.
- **The cross-modal loss learns what it was asked to, and recovers part of the loss.** With it the model
  reaches 0.435 / 0.412, better than the SAR pipeline alone but not better than the
  model it modifies (R34 SAR, 0.441 / 0.422). Its common embeddings agree where the scene is unchanged and disagree where it changed: mean
  cosine similarity on clean test pixels is 0.88 inside intact, 0.51 inside damaged and
  0.27 inside destroyed footprints (3 seeds). Without SAR the destroyed value rises to
  0.65: with no post-event evidence nothing looks changed. Cross-sensor *disagreement* is
  thus a learned, readable damage cue, which neither CROMA- nor DeCUR-style "always agree" alignment would give;
  we did not have time to feed it to the decoder or the doubt score.
- **The two branches do learn different representations.** Linear CKA [12] between optical and SAR encoder
  features at the same footprint pixels (val, seed 0, ResNet-34 SAR model; computed before the switch) is 0.02–0.17 from the
  first to the deepest scale, while the same branch trained with two seeds reaches
  0.67 (optical) and 0.71 (SAR) at the deepest scale and above
  0.94 at the second. Separate encoders are not two copies of one image model: each branch
  learns features the other does not have, which is what the gate weighs.

## 6. Error analysis (I14)

Test split, 14229 buildings; seed 0 for the seven models below, and seeds 0–2 for the same-augmentation models
(both SAR encoders). Threshold and
temperature from clean val; coverage on clean test is 83%.

**Error types on clean data (full model).**

| | correct | missed destroyed | missed damaged | severity confusion | false alarm |
|---|---|---|---|---|---|
| accepted | 11633 | 45 | 119 | 12 | 12 |
| sent to field team | 1464 | 46 | 96 | 112 | 690 |

Accepted buildings are 98.4% correct. The field-team list (2408 buildings) contains
most false alarms and most severity confusions — the hard, ambiguous cases — but also
1464 buildings that were in fact classified correctly; that is the price of abstention.
The dominant remaining failure is *missed damage*: damaged or destroyed buildings accepted as intact.

**Across conditions (seed 0).** Destroyed buildings accepted as *intact* without a flag (coverage in brackets);
lower is better at similar coverage.

| Model | Clean | SAR shift 8 px | Speckle L=1 | Optical missing | Optical wrong tile | SAR missing |
|---|---|---|---|---|---|---|
| **Full model** | 45 (0.83) | 44 (0.83) | 77 (0.87) | 41 (0.81) | 45 (0.82) | 70 (0.76) |
| Full design, R34 SAR (previous main) | 45 (0.84) | 48 (0.84) | 66 (0.83) | 45 (0.82) | 43 (0.81) | 85 (0.81) |
| Gated + aug, no gate sup. (R34 SAR) | 53 (0.85) | 55 (0.85) | 45 (0.79) | 62 (0.85) | 55 (0.83) | 78 (0.80) |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 49 (0.84) | 47 (0.84) | 99 (0.89) | 55 (0.84) | 45 (0.82) | 109 (0.84) |
| Early fusion + aug | 56 (0.84) | 57 (0.84) | 96 (0.89) | 86 (0.88) | 62 (0.83) | 87 (0.79) |
| SAR only | 50 (0.82) | 47 (0.83) | 261 (1.00) | 50 (0.82) | 50 (0.82) | 138 (0.64) |
| Early fusion (no aug) | 52 (0.84) | 55 (0.84) | 261 (1.00) | 57 (0.55) | 122 (0.84) | 148 (0.85) |

**Same-augmentation comparison, three seeds.** The full and ungated models with each SAR encoder, and the
unsupervised gate (ResNet-34 SAR), were analysed on all three seeds (mean ± SD over seeds; mean coverage in brackets):

| Model (seeds) | Clean | SAR shift 8 px | Speckle L=1 | Optical missing | Optical wrong tile | SAR missing | sum |
|---|---|---|---|---|---|---|---|
| **Full model** (3) | 42 ± 3 (0.83) | 44 ± 1 (0.83) | 82 ± 21 (0.86) | 40 ± 8 (0.79) | 39 ± 9 (0.80) | 85 ± 18 (0.80) | 332 ± 17 |
| Gated + aug, no gate sup. (R34 SAR) (3) | 48 ± 5 (0.85) | 51 ± 3 (0.85) | 56 ± 8 (0.80) | 49 ± 11 (0.81) | 46 ± 7 (0.82) | 83 ± 5 (0.81) | 333 ± 11 |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) (3) | 48 ± 1 (0.83) | 47 ± 1 (0.83) | 84 ± 34 (0.86) | 50 ± 6 (0.82) | 46 ± 5 (0.81) | 91 ± 13 (0.81) | 364 ± 36 |
| Full, evidence gate target (R34 SAR) (3) | 48 ± 3 (0.84) | 49 ± 4 (0.84) | 63 ± 4 (0.83) | 54 ± 1 (0.81) | 52 ± 4 (0.80) | 80 ± 4 (0.77) | 347 ± 12 |
| Full design, R34 SAR (previous main) (3) | 47 ± 2 (0.84) | 49 ± 1 (0.84) | 58 ± 12 (0.79) | 53 ± 6 (0.82) | 49 ± 5 (0.81) | 81 ± 12 (0.79) | 337 ± 29 |
| Two-branch + aug, R34 SAR (3) | 46 ± 2 (0.84) | 50 ± 4 (0.84) | 60 ± 11 (0.83) | 49 ± 16 (0.77) | 57 ± 11 (0.80) | 89 ± 17 (0.81) | 352 ± 22 |
| R34 SAR + speckle-aware SAR input (3) | 50 ± 2 (0.83) | 46 ± 2 (0.83) | 63 ± 22 (0.78) | 42 ± 11 (0.67) | 41 ± 11 (0.69) | 95 ± 9 (0.84) | 336 ± 25 |
| R34 SAR + SAR input + cross-modal loss (3) | 53 ± 2 (0.84) | 50 ± 6 (0.84) | 67 ± 21 (0.80) | 48 ± 10 (0.76) | 44 ± 11 (0.75) | 93 ± 9 (0.83) | 355 ± 32 |

Summed over the six conditions the full model accepts 332 ± 17
destroyed buildings as intact (seeds 322 / 318 / 355), the ungated model with the same encoders
364 ± 36 (404 / 316 / 372). With ResNet-34 for SAR the
numbers are 337 ± 29 (gated), 352 ±
22 (ungated) and 333 ± 11
(unsupervised gate). The gated models miss fewer on average in both pairs, but the seed-to-seed spread is as
large as the gaps, so **the gate gives no reliable building-level advantage**. Per-condition differences
are not stable either (an early single-seed reading of the ResNet-34 models, gate better with optical missing
and worse under speckle, did not hold over three seeds), so we do not claim them.
Coverage also differs between models (a model that flags more buildings naturally misses fewer), which adds noise.
Against augmented early fusion (seed 0 only) the two-branch models miss fewer destroyed buildings in most
conditions (e.g. speckle 77 for the full model vs 96); with one
seed this is a hint, not a result.
The non-augmented models show the failure the project is about: under strong speckle early fusion and SAR only
flag almost nothing (coverage 100% and 100%) and accept
261 and 261 destroyed buildings as intact —
**confidently wrong**. Augmentation, not the gate, is what removes this.

**Are the reasons right?**

| Condition | flagged | expected reason | agreement | sar missing | optical missing | misalignment | high speckle | optical conflict | model uncertain |
|---|---|---|---|---|---|---|---|---|---|
| Clean | 2408 | model uncertain | 0.91 | 0 | 0 | 0 | 7 | 198 | 2203 |
| SAR shift 8 px | 2456 | misalignment | 0.00 | 0 | 0 | 0 | 6 | 197 | 2253 |
| Speckle L=1 | 1816 | high speckle | 1.00 | 0 | 0 | 0 | 1816 | 0 | 0 |
| Optical missing | 2670 | optical missing | 1.00 | 0 | 2670 | 0 | 0 | 0 | 0 |
| Optical wrong tile | 2523 | optical conflict | 0.63 | 0 | 0 | 0 | 22 | 1584 | 917 |
| SAR missing | 3420 | sar missing | 1.00 | 3420 | 0 | 0 | 0 | 0 | 0 |

Reasons that are read directly from a signal (SAR missing, optical missing, high speckle) are always correct.
"Optical conflict" is right 63% of the time for a wrong optical tile, and on clean data
the reason is "model uncertain" for 91% of flagged buildings. **Misalignment is never
detected** (0%): on clean validation tiles the correlation peak already lies at the
search boundary so often that the threshold ends at the maximum offset (1.41 in units of 16 px).
Real BRIGHT SAR is only roughly aligned with optical even before our shift, and edge maps of optical and SAR
correlate weakly. Since shifts barely hurt accuracy (§5.2), we report this as a limitation instead of tuning on
test.

**Block visiting order.** Share of all destroyed buildings inside the top-ranked 10 % of blocks (random: 0.10).

| Model | Clean | SAR shift 8 px | Speckle L=1 | Optical missing | Optical wrong tile | SAR missing |
|---|---|---|---|---|---|---|
| **Full model** | 0.68 | 0.67 | 0.62 | 0.61 | 0.62 | 0.51 |
| Full design, R34 SAR (previous main) | 0.65 | 0.64 | 0.54 | 0.61 | 0.64 | 0.41 |
| Gated + aug, no gate sup. (R34 SAR) | 0.66 | 0.66 | 0.62 | 0.55 | 0.61 | 0.44 |
| Two-branch fixed 0.5 + aug (EffNet-B2 SAR) | 0.70 | 0.68 | 0.59 | 0.64 | 0.67 | 0.45 |
| Early fusion + aug | 0.57 | 0.59 | 0.53 | 0.55 | 0.52 | 0.40 |
| SAR only | 0.63 | 0.64 | 0.21 | 0.63 | 0.63 | 0.15 |
| Early fusion (no aug) | 0.59 | 0.58 | 0.22 | 0.27 | 0.41 | 0.39 |

On clean data, the top 10 % of blocks contain 68% of all destroyed buildings. With SAR
missing the ranking degrades for both models (full 51%), which is again the case where
an optical-only fallback would help.

**Demo.** `app/demo.py` (Gradio) shows a tile, lets the user corrupt one input and displays the damage map,
the field-team buildings with reasons, the gate weights and the block order. It ships with four test tiles:
one *typical* tile, chosen before looking at the model's output as the tile with the median number of destroyed
buildings among test tiles that contain any (most test tiles contain none), and the three test tiles with the
most destroyed buildings. On the typical tile (4 destroyed buildings) the model finds none of them directly; it sends two to the field
team and two pass without a flag, clean and under strong speckle alike — an honest picture of the limits in
§5.2. On the strongest example (13 destroyed) it finds 7 directly and flags 6 on clean data; under speckle it
drops its *destroyed* predictions and sends all 13 to the field team while the gate moves towards optical
(w<sub>opt</sub> ≈ 0.7). A failure case is kept: a dense collapsed block (28 destroyed) where none is found
directly, 7 are called *damaged* and 21 go to the field team. With SAR missing the demo shows another limit: the
model still calls most buildings on the tile *intact* and flags only a minority, which is too optimistic when there
is no damage evidence at all. These counts are from three tiles and one seed and only illustrate §5–6. The backup recording
follows the same order (typical, strong example, failure).

![Demo tiles (test split, full model, crops of 512 px). Rows 1–2: typical tile, clean and strong speckle. Rows 3–4: strong example, clean and strong speckle. Row 5: failure case. Blue = sent to a field team. Counts under each prediction are for the whole tile. Imagery: BRIGHT (optical and labels CC-BY-NC-4.0, SAR CC-BY-4.0).](figures/examples.jpg){width=70%}

**Learned abstention ("doubt"), added after the main study.** The top-probability rule cannot see that a confident
*intact* sits on a tile whose SAR is missing, or that the gate has moved its weight to optical. We fitted a small
logistic regression on **validation** buildings (all conditions pooled) that predicts whether a building's label is
wrong from its calibrated probabilities, the tile's quality signals, the gate weight and the building area, with
errors on damaged and destroyed buildings up-weighted. Its acceptance threshold is also set on clean val (80 %).
Evaluated once on test, summed or averaged over all 15 conditions:

| Model (seeds) | rule | coverage | missed destroyed, sum over 15 conditions | AURC destroyed (random) | caught @20 % |
|---|---|---|---|---|---|
| **Full model** (3) | top probability | 0.82 | 700 | 0.768 (0.639) | 0.74 |
|  | doubt (val threshold) | 0.78 | 489 | 0.302 | 0.52 |
|  | doubt (same coverage) | 0.82 | 569 | 0.302 | 0.52 |
| Two-branch + aug (EffNet-B2 SAR) (3) | top probability | 0.83 | 798 | 0.748 (0.637) | 0.73 |
|  | doubt (val threshold) | 0.78 | 526 | 0.303 | 0.49 |
|  | doubt (same coverage) | 0.83 | 643 | 0.303 | 0.49 |
| Full, 15k iterations (R34 SAR) (3) | top probability | 0.83 | 783 | 0.787 (0.724) | 0.77 |
|  | doubt (val threshold) | 0.80 | 619 | 0.352 | 0.67 |
|  | doubt (same coverage) | 0.83 | 708 | 0.352 | 0.67 |
| Two-branch + aug, 15k iterations (R34 SAR) (3) | top probability | 0.83 | 813 | 0.800 (0.700) | 0.76 |
|  | doubt (val threshold) | 0.80 | 624 | 0.303 | 0.67 |
|  | doubt (same coverage) | 0.83 | 723 | 0.303 | 0.67 |
| Full, 15k, 3-seed ensemble (R34 SAR) (1) | top probability | 0.83 | 666 | 0.776 (0.718) | 0.80 |
|  | doubt (val threshold) | 0.79 | 516 | 0.319 | 0.72 |
|  | doubt (same coverage) | 0.83 | 633 | 0.319 | 0.72 |
| Full design, R34 SAR (previous main) (3) | top probability | 0.82 | 759 | 0.773 (0.635) | 0.72 |
|  | doubt (val threshold) | 0.79 | 547 | 0.290 | 0.63 |
|  | doubt (same coverage) | 0.82 | 651 | 0.290 | 0.63 |
| R34 SAR + speckle-aware SAR input (3) | top probability | 0.79 | 756 | 0.776 (0.641) | 0.69 |
|  | doubt (val threshold) | 0.76 | 576 | 0.321 | 0.54 |
|  | doubt (same coverage) | 0.79 | 647 | 0.321 | 0.54 |
| R34 SAR + SAR input + cross-modal loss (3) | top probability | 0.82 | 813 | 0.790 (0.620) | 0.71 |
|  | doubt (val threshold) | 0.78 | 561 | 0.315 | 0.56 |
|  | doubt (same coverage) | 0.82 | 645 | 0.315 | 0.56 |

At the **same coverage** the doubt score accepts fewer destroyed buildings as intact in every seed and model we
analysed (569 vs 700 for the
full model), and it changes the destroyed-class AURC from **worse than random** (0.768
vs a random reference of 0.639) to clearly better (0.302).
The top-probability rule fails here because most destroyed buildings are misclassified *confidently*; the doubt
score uses the evidence that they might be destroyed. The cost is that, at a fixed 20 % budget, it catches a
smaller share of all misclassified destroyed buildings (0.52 vs
0.74): it ranks the whole list better but is less sharp at the very top.
For the 5,000-iteration models the grid was re-run in a separate folder only to store per-building signals; their
reported grids are unchanged.

## 7. Limitations, conclusion, AI use

**Limitations.** (1) Seeds: three for key models, one for others; differences below one standard deviation
are not claimed. (2) ~5,000 iterations instead of BRIGHT's 50,000, and Türkiye-only training (777 tiles):
absolute numbers are not comparable with BRIGHT's, and §5.6 shows that 15,000 iterations already add about
two points; the main comparisons use the 5,000-iteration models. (3) Tiles in the standard split can be spatial neighbours,
so train–test leakage through shared context is possible; a city-wise split was not run. (4) Corruptions are
synthetic; real misregistration and real speckle differ. (5) The alignment signal does not work on this data.
(6) Footprints are taken from the reference labels, i.e. perfect; real OSM or cadastre footprints are
incomplete and offset, and destroyed buildings may be missing from them, which would hide exactly the cases
that matter. (7) Gate supervision uses the known injected corruption; in deployment this only acts through the learned
signals. (8) The building-level error analysis has three seeds for the same-augmentation models and the §5.7 variants; the other models have one.
(9) The main model switched to an EfficientNet-B2 SAR branch late; the ablation chain (no augmentation,
unsupervised gate), the extra methods of §5.6 (longer training, ensembles) and the CKA analysis were run with
ResNet-34 for SAR and are labelled so. The modality-specific variants of §5.7 were run at 5,000 iterations only, without tuning (window size,
loss weight, margin); the learned cross-modal disagreement was measured but not yet used for prediction. (10) Reproducibility: data is downloaded at a pinned
Hugging Face revision; GPU training is not bit-exact across hardware, so re-runs differ within the seed
spread reported here. Configs, seeds and the git commit of every run are stored with its results.

**Conclusion.** Giving each sensor its own encoder, ResNet-34 for optical and a smaller EfficientNet-B2 for
SAR, keeps the accuracy of two identical encoders with a third fewer parameters, and the two branches learn
clearly different features. Corruption augmentation with two encoders gives robustness without losing clean accuracy;
a reliability gate does not add accuracy, but with weak supervision it becomes a readable statement of which
sensor the model trusts; at building level it shows no reliable gain over three seeds, so better supervision
targets (e.g. keeping SAR weight up under speckle) are the next step. Combined with temperature scaling and building-level abstention, the system keeps
calibrated under corruption, sends most of its destroyed-building mistakes to a field team, and tells the
coordinator why — except for misalignment, which our signal fails to detect. Training longer (15,000 iterations) and averaging three seeds
each add about two points and combine (best system: 0.475 / 0.459); a learned
abstention score that reads the quality signals makes the field-team list much better at catching destroyed
buildings than the top probability. Negative results (no gain from
the gate, failed AURC criterion, worse than optical-only with SAR missing, no gain from the evidence gate
target, the optical fallback, the building-level loss or the speckle-aware SAR input) are reported as such.
The two sensors need different representations, as the CKA analysis shows, but on this already-filtered SAR
the network learns them from the raw amplitude better than from our hand-made SAR features.

**Success criteria (set before the final run).** S1 clean mIoU no more than 1 point below early fusion:
met (0.443 vs 0.440). S2 consistent advantage on the corrupted grid: met against
early fusion in all seeds (0.414–0.426 vs
0.359–0.379), **not** met against the augmented ungated
model. S3 destroyed-class AURC clearly better than random: **not met** with the planned top-probability rule; met
by the learned doubt score added afterwards (§6), which we report separately because it was not part of the plan. S4 lower ECE under corruption: met, but narrowly with the EfficientNet-B2 SAR branch (mean over the corruptions
0.031 vs 0.037 for early fusion; 0.015 with ResNet-34 for SAR).
S5 gate overhead below 10 %: met (3.8%).

**Use of AI.** Claude (Anthropic) was used throughout as a coding and writing assistant: for discussing the
project idea and plan, writing and testing the code in `src/`, `scripts/` and `app/`, running the Kaggle
experiments through the command line, and drafting this report. Design decisions, the evaluation protocol
and the interpretation were reviewed by the author; all numbers come from the logged results.

## References

[1] H. Chen, J. Song, O. Dietrich, C. Broni-Bediako, W. Xuan, J. Wang, X. Shao, Y. Wei, J. Xia, C. Lan,
K. Schindler, N. Yokoya. BRIGHT: a globally distributed multimodal building damage assessment dataset with
very-high-resolution for all-weather disaster response. *Earth System Science Data* 17, 6217, 2025.
arXiv:2501.06019.
[2] H. Chen, H. Huang, H. Wang, et al. Advancing all-weather building damage mapping to the instance level:
outcomes and insights from the 2026 BRIGHT Challenge. arXiv:2607.22746, 2026.
[3] R. Zhu, X. Lan. Multimodal building damage assessment method fusing adaptive attention mechanism and
state-space modeling. *Sensors* 26(2):638, 2026.
[4] L. Russo, D. Tapete, S. L. Ullo, P. Gamba. A deep learning framework for rapid building damage detection
through multimodal data fusion: application to the 2025 Myanmar earthquake. *ISPRS Annals* XI-3-2026, 927, 2026.
[5] Z. Zhao, Y. Xu, A. Lu, C. Li, J. Tang. Towards robust optical–SAR object detection under missing
modalities: a dynamic quality-aware fusion framework. arXiv:2512.22447.
[6] M. Gonzalez-Calabuig, K.-H. Cohrs, V. Nedungadi, et al. SHRUG-FM: reliability-aware foundation models
for Earth observation. arXiv:2511.10370.
[7] B. L. C. Borges, B. M. Pacheco, D. Silva. Soft Dice Confidence: a near-optimal confidence estimator for
selective prediction in semantic segmentation. arXiv:2402.10665.
[8] A. Fuller, K. Millard, J. R. Green. CROMA: remote sensing representations with contrastive radar-optical
masked autoencoders. *NeurIPS* 2023. arXiv:2311.00566.
[9] Y. Wang, C. M. Albrecht, N. A. A. Braham, C. Liu, Z. Xiong, X. X. Zhu. Decoupling common and unique
representations for multimodal self-supervised learning. *ECCV* 2024. arXiv:2309.05300.
[10] J.-S. Lee. Digital image enhancement and noise filtering by use of local statistics. *IEEE TPAMI* 2(2):165–168, 1980.
[11] R. Touzi, A. Lopes, P. Bousquet. A statistical and geometrical edge detector for SAR images. *IEEE TGRS*
26(6):764–773, 1988.
[12] S. Kornblith, M. Norouzi, H. Lee, G. Hinton. Similarity of neural network representations revisited. *ICML* 2019.
