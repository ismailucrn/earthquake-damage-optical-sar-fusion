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
> split the full model matches the early-fusion baseline on clean data ({{gated.clean:.3f}} vs
> {{baseline.clean:.3f}} mIoU) and is more robust over 14 corruptions ({{gated.corr:.3f}} vs
> {{baseline.corr:.3f}}), but the robustness comes from corruption **augmentation**: an ungated two-branch model
> trained the same way does as well or slightly better ({{two_branch_aug.corr:.3f}}, within the seed spread). What the supervised gate adds is
> *interpretability*: it moves to optical when SAR is missing (w<sub>opt</sub> = {{gated.w.sar_missing:.2f}}) and
> to SAR when optical is missing ({{gated.w.optical_missing:.2f}}). The same explicit quality signals that drive
> the gate give a **reason** for every building that the calibrated model sends to a field team. Flagging the 20 % least confident buildings catches
> {{gated.missed_destroyed_caught_20:.0%}} of the destroyed buildings the model got wrong (random: 20 %).
> With a ResNet-34 SAR branch (our earlier main model, {{gated_r34.clean:.3f}} / {{gated_r34.corr:.3f}}), a 3-seed ensemble raised both scores by about two points ({{gated_ens.clean:.3f}} / {{gated_ens.corr:.3f}}),
> equally with or without the gate, and training 3× longer gave a similar gain at no extra inference cost
> ({{gated_long.clean:.3f}} / {{gated_long.corr:.3f}}); combining both gives {{gated_long_ens.clean:.3f}} / {{gated_long_ens.corr:.3f}}.
> A learned abstention score that also reads the quality signals turns the destroyed-class AURC from worse than
> random into clearly better (§6). A SAR-preserving gate target, an optical fallback and a building-level loss did not help (§5.6).
> Treating SAR with its own representation (§5.7): the two branches learn clearly different features (CKA
> {{cka.gated_s0.deep:.2f}} at the deepest scale vs {{cka_pairs.gated.sar.deep:.2f}} between seeds of one branch); the SAR-specific
> encoder of the main model is {{bench.gated.params_M:.0f}} M instead of {{bench.gated_r34.params_M:.0f}} M parameters at equal accuracy; a speckle-aware SAR input pipeline did **not** help on this pre-filtered
> SAR; and a label-aware cross-modal loss learns embeddings that agree on intact ({{xm.clean.intact:.2f}}) and disagree on
> destroyed buildings ({{xm.clean.destroyed:.2f}}), a readable damage cue, without raising mIoU.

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
model's *destroyed* IoU falls from {{gated.ciou.clean.destroyed:.2f}} to {{gated.ciou.sar_missing.destroyed:.2f}};
without optical it falls only to {{gated.ciou.optical_missing.destroyed:.2f}}. Alone, SAR finds destroyed buildings
better ({{sar_only.iou.destroyed:.2f}}) and optical finds *damaged* ones slightly better ({{optical_only.iou.damaged:.2f}} vs
{{sar_only.iou.damaged:.2f}}, probably a building-type prior, since optical cannot see the damage itself); fused, the destroyed IoU
({{gated.iou.destroyed:.2f}}) is above either sensor alone. In the setting of RGB vs. depth that the course mentions as a
borderline case, two channels of one observation could be stacked; here they are two observations from different
sensors and dates, which is why each can break independently. On clean data, stacking them (early fusion,
{{baseline.clean:.3f}}) is as good as separate encoders ({{gated.clean:.3f}}); the separate representation pays off only
when an input degrades (corrupted mean {{baseline.corr:.3f}} vs {{gated.corr:.3f}}; with the same augmentation
early fusion reaches {{baseline_aug.clean:.3f}} clean / {{baseline_aug.corr:.3f}} corrupted, one seed).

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
same accuracy with {{bench.gated.params_M:.1f}} M instead of {{bench.gated_r34.params_M:.1f}} M parameters, and the SAR branch carries
more on its own when optical is missing. On validation it is not better than the ResNet-34 version
({{val.gated.clean:.3f}} vs {{val.gated_r34.clean:.3f}} clean), so the switch is a design choice for modality-specific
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
Its cost is {{bench.gated.gate_ms:.1f}} ms per tile, {{bench.gated.gate_share:.1%}} of the full model's time.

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

{{table:main}}

**Unimodal (I10).** SAR alone ({{sar_only.clean:.3f}}) is clearly better than optical alone
({{optical_only.clean:.3f}}), and the early-fusion baseline adds {{baseline.clean:.3f}} − {{sar_only.clean:.3f}}
on top of SAR only. Optical alone can only learn a prior from building appearance, which is visible in its
low *destroyed* IoU ({{optical_only.iou.destroyed:.3f}}). This agrees with BRIGHT's finding that with known
footprints the optical gain is small. For every model the *damaged* class is the weak point (IoU
{{gated.iou.damaged:.3f}} for the full model): with ~3 % of buildings and a visual signature between intact and
destroyed, a coordinator should read "damaged" as "uncertain, check" rather than as a reliable label.

**Ablation (I11).** The ablation chain was run with ResNet-34 for SAR. Without augmentation, separate encoders may help a little (two-branch
{{two_branch.clean:.3f}}, gated {{gated_noaug.clean:.3f}}), but these rows have one seed each and the gap is
close to the seed spread of the 3-seed rows, so we do not claim it. With augmentation, the three
two-branch variants are within one standard deviation of each other on both clean and corrupted data
(two-branch {{two_branch_aug_r34.corr:.3f}} ± {{two_branch_aug_r34.corr_std:.3f}}, gated without supervision
{{gated_nosup.corr:.3f}} ± {{gated_nosup.corr_std:.3f}}, full {{gated_r34.corr:.3f}} ± {{gated_r34.corr_std:.3f}}). With the
EfficientNet-B2 SAR branch the picture is the same: full {{gated.corr:.3f}} ± {{gated.corr_std:.3f}}, ungated
{{two_branch_aug.corr:.3f}} ± {{two_branch_aug.corr_std:.3f}}.
**The gate does not improve the score; augmentation does.** Augmenting the early-fusion model costs clean
accuracy ({{baseline_aug.clean:.3f}}) — the second encoder seems to be what lets a model absorb the
corruptions without losing clean performance.

### 5.2 Robustness to missing, noisy and conflicting inputs (I12)

{{table:grid}}

![Pixel mIoU under increasing SAR shift and speckle (test, mean over seeds).](figures/robustness_test.png)

Three observations. (i) **SAR shifts up to 16 px barely matter** for any model (early fusion
{{baseline.cond.sar_shift_16:.3f}} at 16 px): at 0.3 m, 16 px is ~5 m, and per-building averaging absorbs it.
(ii) **Speckle and missing optical break the non-augmented models**: under speckle L = 1 early fusion drops to
{{baseline.cond.sar_speckle_L1:.3f}} while the augmented two-branch models keep {{two_branch_aug.cond.sar_speckle_L1:.3f}} (ungated) and {{gated.cond.sar_speckle_L1:.3f}} (full model).
With the ResNet-34 SAR branch, gate supervision cost something here (full {{gated_r34.cond.sar_speckle_L1:.3f}} vs unsupervised gate
{{gated_nosup.cond.sar_speckle_L1:.3f}}): the target pushes weight to optical, which carries less damage
information than noisy SAR. With EfficientNet-B2 the supervised gate is not behind the ungated model under speckle. (iii) **With SAR missing every fused model is worse than optical only**
(full {{gated.cond.sar_missing:.3f}} vs {{optical_only.cond.sar_missing:.3f}}); a dedicated optical fallback would
be the better engineering choice for that case, and the abstention below is the safety net.

### 5.3 What the gate learned

{{table:gate}}

![Mean optical weight per test condition.](figures/gate_weights_test.png)

Without supervision (run with the ResNet-34 SAR branch only) the gate's weights barely move between conditions (table above): end-to-end training alone
does not make it react to input quality, even with corruption augmentation. With the weak supervision derived
from the known corruption, it reacts as intended and stays near 0.5 on clean data. The abstention reasons
(§6) are computed from the same quality signals, not from the gate weights, so they work for every model.

### 5.4 Calibration and abstention

{{table:selective}}

Temperature scaling (fitted on clean val) brings the full model's clean ECE to {{gated.ece_clean:.3f}}; over
the 14 corrupted test conditions its ECE stays at {{gated.ece_corr_min:.3f}}–{{gated.ece_corr_max:.3f}}, against
{{baseline.ece_corr_min:.3f}}–{{baseline.ece_corr_max:.3f}} for early fusion. The planned criterion on the
destroyed-class risk–coverage curve fails: AURC restricted to destroyed buildings is *worse* than random
abstention ({{gated.AURC_destroyed:.3f}} vs {{gated.random_risk_destroyed:.3f}}), because many destroyed buildings
are predicted *intact* with high confidence. The more useful question for a coordinator is different — of the
destroyed buildings the model gets wrong, how many end up in the field-team list? Flagging 10 / 20 / 30 % of
buildings catches {{gated.missed_destroyed_caught_10:.0%}} / {{gated.missed_destroyed_caught_20:.0%}} /
{{gated.missed_destroyed_caught_30:.0%}} of them (random flagging: 10 / 20 / 30 %).

![Share of misclassified destroyed buildings that are flagged, by flagging budget (test, clean).](figures/triage_test.png)

Abstention itself is not a multimodal effect: SAR only catches {{sar_only.missed_destroyed_caught_20:.0%}} at the same
20 % budget and early fusion {{baseline.missed_destroyed_caught_20:.0%}}. What fusion adds to abstention is
(a) calibration that survives corrupted inputs (ECE above) and (b) reasons that need both sensors — a missing
or conflicting optical tile can only be detected when there is an optical input to check against SAR.

### 5.5 Cost (I13)

{{table:benchmark}}

The full model costs more parameters, time and memory than early fusion because of the second encoder, but
with EfficientNet-B2 for SAR it is {{bench.gated.params_M:.1f}} M instead of {{bench.gated_r34.params_M:.1f}} M parameters (slightly slower,
{{bench.gated.ms_per_tile:.0f}} vs {{bench.gated_r34.ms_per_tile:.0f}} ms); the gate itself is {{bench.gated.gate_share:.1%}} of the time. At {{bench.gated.ms_per_tile:.0f}} ms per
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

{{table:extra}}

The last column is the number of destroyed buildings accepted as intact without a flag, summed over the six
error-analysis conditions (mean over seeds where there are three).

- **Ensembles help the most, but not because of the gate.** The 3-seed ensemble raises clean / corrupted mIoU
  to {{gated_ens.clean:.3f}} / {{gated_ens.corr:.3f}} (gated) and {{two_branch_aug_ens.clean:.3f}} / {{two_branch_aug_ens.corr:.3f}}
  (ungated), and lowers missed destroyed buildings ({{eas.gated_ens.missed_total:.0f}} and {{eas.two_branch_aug_ens.missed_total:.0f}}
  vs {{eas.gated_r34.missed_total:.0f}} and {{eas.two_branch_aug_r34.missed_total:.0f}} for single models). Gated and ungated ensembles are
  equal, so the gain comes from averaging. It costs three forward passes, and since it uses all seeds there is
  no seed spread to report.
- **Flip TTA** gives a similar but smaller gain for one model (seed 0: {{s0.gated_r34.clean:.3f}} → {{gated_tta.clean:.3f}} clean,
  {{s0.gated_r34.corr:.3f}} → {{gated_tta.corr:.3f}} corrupted), also at three forward passes.
- **The optical fallback fixes the pixel score but not the coordinator's problem.** With SAR missing, mIoU rises to
  {{gated_fb.cond.sar_missing:.3f}}, equal to optical only, but destroyed buildings accepted as intact rise too
  (SAR missing: {{eas.gated_fb.missed_d.sar_missing:.0f}} vs {{eam.gated_r34.missed_d.sar_missing}} for the same seed; ensemble
  {{eas.gated_ens_fb.missed_d.sar_missing:.0f}} vs {{eas.gated_ens.missed_d.sar_missing:.0f}}). The optical-only model is
  confidently wrong about damage it cannot see, so it sends fewer buildings to a field team (coverage
  {{eas.gated_fb.cov.sar_missing:.2f}} vs {{eam.gated_r34.cov.sar_missing:.2f}}). We do not
  recommend it as a safety improvement.
- **The evidence gate target does what it was designed to do** — under speckle L = 1 the optical weight is
  {{gated_ev.w.sar_speckle_L1:.2f}} instead of {{gated_r34.w.sar_speckle_L1:.2f}}, and speckle mIoU rises from
  {{gated_r34.cond.sar_speckle_L1:.3f}} to {{gated_ev.cond.sar_speckle_L1:.3f}} (seed ranges overlap) — but the overall
  score does not change ({{gated_ev.clean:.3f}} / {{gated_ev.corr:.3f}}), SAR-missing mIoU drops slightly
  ({{gated_ev.cond.sar_missing:.3f}}) and missed destroyed buildings do not fall ({{eas.gated_ev.missed_total:.0f}}). A negative result.
- **Longer training is a real gain** (3 seeds each): 15,000 iterations raise the full model to
  {{gated_long.clean:.3f}} ± {{gated_long.clean_std:.3f}} clean and {{gated_long.corr:.3f}} ± {{gated_long.corr_std:.3f}} corrupted
  (5,000 iterations: {{gated_r34.clean:.3f}} / {{gated_r34.corr:.3f}}) and the ungated model to {{two_branch_aug_long.clean:.3f}} /
  {{two_branch_aug_long.corr:.3f}}; even the worst long seed ({{gated_long.corr_seeds_min:.3f}} corrupted) beats the short-run mean.
  The best validation checkpoints came at iterations {{gated_long.best_iters}} (full) and {{two_branch_aug_long.best_iters}}
  (ungated), so the 5,000-iteration budget of the main study was too short. Gated and ungated models stay within one
  standard deviation of each other, so the conclusion about the gate does not change. A single long-trained model
  comes close to the 5,000-iteration ensemble at a third of its inference cost. The building-level error analysis
  (§6) was not repeated for these models.

- **The building-level loss has no clear effect.** On test it moves the long full model to
  {{gated_bld_long.clean:.3f}} / {{gated_bld_long.corr:.3f}} and damaged / destroyed IoU to
  {{gated_bld_long.iou.damaged:.2f}} / {{gated_bld_long.iou.destroyed:.2f}} (without: {{gated_long.iou.damaged:.2f}} /
  {{gated_long.iou.destroyed:.2f}}), and missed destroyed buildings to {{eas.gated_bld_long.missed_total:.0f}} (without:
  {{eas.gated_long.missed_total:.0f}}), but the seeds overlap and on validation it is worse ({{val.gated_bld_long.clean:.3f}} vs
  {{val.gated_long.clean:.3f}} clean), so a validation-based choice would not keep it. *Damaged* stays the weakest class.
- **Ensembling the long-trained models gives the best numbers of the study**: {{gated_long_ens.clean:.3f}} clean and
  {{gated_long_ens.corr:.3f}} corrupted for the gated ensemble ({{two_branch_aug_long_ens.clean:.3f}} / {{two_branch_aug_long_ens.corr:.3f}}
  ungated), with the fewest destroyed buildings accepted as intact ({{eas.gated_long_ens.missed_total:.0f}}).

**Which one would we deploy?** Chosen on validation, as for every other decision. Mean over the corruptions on
val: gated long ensemble {{val.gated_long_ens.corr:.3f}}, ungated long ensemble {{val.two_branch_aug_long_ens.corr:.3f}}, long-trained
single models {{val.gated_long.corr:.3f}} (gated) to {{val.two_branch_aug_bld_long.corr:.3f}} (ungated with building loss). Validation and test agree: the gated long ensemble is the most
accurate system we have, at three times the inference cost of one model (about {{bench.gated_r34.ms_per_tile:.0f}} ms × 3 per tile on a T4,
under a minute for the 224 test tiles). If one model must suffice, the long-trained one is the choice. The gap
between the gated and ungated ensembles ({{gated_long_ens.corr:.3f}} vs {{two_branch_aug_long_ens.corr:.3f}} on test) is small and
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
| **Full model: EfficientNet-B2 SAR (main)** | {{gated.clean:.3f}} ± {{gated.clean_std:.3f}} | {{gated.corr:.3f}} ± {{gated.corr_std:.3f}} | {{gated.cond.sar_missing:.3f}} | {{gated.cond.sar_speckle_L1:.3f}} | {{gated.cond.optical_missing:.3f}} | {{gated.iou.destroyed:.2f}} | {{eas.gated.missed_total:.0f}} | {{val.gated.clean:.3f}} / {{val.gated.corr:.3f}} |
| Ungated, EfficientNet-B2 SAR | {{two_branch_aug.clean:.3f}} ± {{two_branch_aug.clean_std:.3f}} | {{two_branch_aug.corr:.3f}} ± {{two_branch_aug.corr_std:.3f}} | {{two_branch_aug.cond.sar_missing:.3f}} | {{two_branch_aug.cond.sar_speckle_L1:.3f}} | {{two_branch_aug.cond.optical_missing:.3f}} | {{two_branch_aug.iou.destroyed:.2f}} | {{eas.two_branch_aug.missed_total:.0f}} | {{val.two_branch_aug.clean:.3f}} / {{val.two_branch_aug.corr:.3f}} |
| Full design, ResNet-34 SAR (previous main) | {{gated_r34.clean:.3f}} ± {{gated_r34.clean_std:.3f}} | {{gated_r34.corr:.3f}} ± {{gated_r34.corr_std:.3f}} | {{gated_r34.cond.sar_missing:.3f}} | {{gated_r34.cond.sar_speckle_L1:.3f}} | {{gated_r34.cond.optical_missing:.3f}} | {{gated_r34.iou.destroyed:.2f}} | {{eas.gated_r34.missed_total:.0f}} | {{val.gated_r34.clean:.3f}} / {{val.gated_r34.corr:.3f}} |
| Ungated, ResNet-34 SAR | {{two_branch_aug_r34.clean:.3f}} ± {{two_branch_aug_r34.clean_std:.3f}} | {{two_branch_aug_r34.corr:.3f}} ± {{two_branch_aug_r34.corr_std:.3f}} | {{two_branch_aug_r34.cond.sar_missing:.3f}} | {{two_branch_aug_r34.cond.sar_speckle_L1:.3f}} | {{two_branch_aug_r34.cond.optical_missing:.3f}} | {{two_branch_aug_r34.iou.destroyed:.2f}} | {{eas.two_branch_aug_r34.missed_total:.0f}} | {{val.two_branch_aug_r34.clean:.3f}} / {{val.two_branch_aug_r34.corr:.3f}} |
| R34 SAR + speckle-aware SAR input (5 channels) | {{gated_sar.clean:.3f}} ± {{gated_sar.clean_std:.3f}} | {{gated_sar.corr:.3f}} ± {{gated_sar.corr_std:.3f}} | {{gated_sar.cond.sar_missing:.3f}} | {{gated_sar.cond.sar_speckle_L1:.3f}} | {{gated_sar.cond.optical_missing:.3f}} | {{gated_sar.iou.destroyed:.2f}} | {{eas.gated_sar.missed_total:.0f}} | {{val.gated_sar.clean:.3f}} / {{val.gated_sar.corr:.3f}} |
| R34 SAR + SAR input + cross-modal loss | {{gated_sar_xm.clean:.3f}} ± {{gated_sar_xm.clean_std:.3f}} | {{gated_sar_xm.corr:.3f}} ± {{gated_sar_xm.corr_std:.3f}} | {{gated_sar_xm.cond.sar_missing:.3f}} | {{gated_sar_xm.cond.sar_speckle_L1:.3f}} | {{gated_sar_xm.cond.optical_missing:.3f}} | {{gated_sar_xm.iou.destroyed:.2f}} | {{eas.gated_sar_xm.missed_total:.0f}} | {{val.gated_sar_xm.clean:.3f}} / {{val.gated_sar_xm.corr:.3f}} |

**How processed is the SAR we receive?** We measured it on {{sardata.tiles}} training tiles. In 8 × 8 windows
the coefficient of variation of the most homogeneous decile has a median of {{sardata.cv_lowest_decile_median:.2f}}
({{sardata.cv_lowest_decile_median_per_tile:.2f}} per tile), well below the 0.52 of single-look amplitude; {{sardata.fraction_zero:.0%}}
of the pixels are exactly 0 (no data or radar shadow) and almost none are saturated. The delivered 8-bit SAR
is therefore already multi-looked or filtered, so part of what a speckle-aware pipeline is meant to do has been
done before it reaches us.

- **A SAR-specific encoder: as accurate, smaller, and why it suits SAR.** EfficientNet-B2 for SAR gives
  {{gated.clean:.3f}} / {{gated.corr:.3f}} (gated) and {{two_branch_aug.clean:.3f}} / {{two_branch_aug.corr:.3f}} (ungated), against
  {{gated_r34.clean:.3f}} / {{gated_r34.corr:.3f}} and {{two_branch_aug_r34.clean:.3f}} / {{two_branch_aug_r34.corr:.3f}} with ResNet-34, with
  {{bench.gated.params_M:.1f}} M instead of {{bench.gated_r34.params_M:.1f}} M parameters but {{bench.gated.ms_per_tile:.0f}} ms instead of
  {{bench.gated_r34.ms_per_tile:.0f}} ms per tile on a T4 (depthwise convolutions are slower per parameter on GPUs).
  What we measured: its SAR branch carries more when optical is missing ({{gated.cond.optical_missing:.3f}} vs
  {{gated_r34.cond.optical_missing:.3f}} gated, {{two_branch_aug.cond.optical_missing:.3f}} vs {{two_branch_aug_r34.cond.optical_missing:.3f}}
  ungated) and its destroyed IoU is higher ({{gated.iou.destroyed:.2f}} vs {{gated_r34.iou.destroyed:.2f}}). Possible reasons, not
  tested separately: the smaller encoder over-fits less on 777 tiles of one channel, and squeeze-and-excitation
  lets it re-weight texture channels, which matters for speckled backscatter. The clean and corrupted differences
  are within the seed spread, and on validation the ResNet-34 version is slightly ahead, so we adopt it for
  modality-specific design and cost, not for a measured accuracy gain. Its calibration is somewhat worse
  (clean ECE {{gated.ece_clean:.3f}} vs {{gated_r34.ece_clean:.3f}}).
- **The speckle-aware input pipeline does not help; a negative result.** It lowers clean and corrupted mIoU
  ({{gated_sar.clean:.3f}} / {{gated_sar.corr:.3f}}), most under speckle and missing optical, and it is also lower on
  validation. Possible reasons are the pre-filtered input above (the hand-made channels repeat or
  amplify what is left of the noise) and that the ImageNet-pretrained first layer is spread over five unfamiliar
  channels. The physics argument for treating SAR differently stands, but on this data the network learns
  what it needs from the single amplitude channel.
- **The cross-modal loss learns what it was asked to, and recovers part of the loss.** With it the model
  reaches {{gated_sar_xm.clean:.3f}} / {{gated_sar_xm.corr:.3f}}, better than the SAR pipeline alone but not better than the
  model it modifies (R34 SAR, {{gated_r34.clean:.3f}} / {{gated_r34.corr:.3f}}). Its common embeddings agree where the scene is unchanged and disagree where it changed: mean
  cosine similarity on clean test pixels is {{xm.clean.intact:.2f}} inside intact, {{xm.clean.damaged:.2f}} inside damaged and
  {{xm.clean.destroyed:.2f}} inside destroyed footprints ({{xm.seeds}} seeds). Without SAR the destroyed value rises to
  {{xm.sar_missing.destroyed:.2f}}: with no post-event evidence nothing looks changed. Cross-sensor *disagreement* is
  thus a learned, readable damage cue, which neither CROMA- nor DeCUR-style "always agree" alignment would give;
  we did not have time to feed it to the decoder or the doubt score.
- **The two branches do learn different representations.** Linear CKA [12] between optical and SAR encoder
  features at the same footprint pixels (val, seed 0, ResNet-34 SAR model; computed before the switch) is {{cka.gated_s0.first:.2f}}–{{cka.gated_s0.deep:.2f}} from the
  first to the deepest scale, while the same branch trained with two seeds reaches
  {{cka_pairs.gated.optical.deep:.2f}} (optical) and {{cka_pairs.gated.sar.deep:.2f}} (SAR) at the deepest scale and above
  {{cka_pairs.gated.sar.second:.2f}} at the second. Separate encoders are not two copies of one image model: each branch
  learns features the other does not have, which is what the gate weighs.

## 6. Error analysis (I14)

Test split, {{ea.n}} buildings; seed 0 for the seven models below, and seeds 0–2 for the same-augmentation models
(both SAR encoders). Threshold and
temperature from clean val; coverage on clean test is {{ea.coverage:.0%}}.

**Error types on clean data (full model).**

{{table:categories}}

Accepted buildings are {{ea.acc_accepted:.1%}} correct. The field-team list ({{ea.abstained}} buildings) contains
most false alarms and most severity confusions — the hard, ambiguous cases — but also
{{ea.abstained_correct}} buildings that were in fact classified correctly; that is the price of abstention.
The dominant remaining failure is *missed damage*: damaged or destroyed buildings accepted as intact.

**Across conditions (seed 0).** Destroyed buildings accepted as *intact* without a flag (coverage in brackets);
lower is better at similar coverage.

{{table:errors}}

**Same-augmentation comparison, three seeds.** The full and ungated models with each SAR encoder, and the
unsupervised gate (ResNet-34 SAR), were analysed on all three seeds (mean ± SD over seeds; mean coverage in brackets):

{{table:errors_seeds}}

Summed over the six conditions the full model accepts {{eas.gated.missed_total:.0f}} ± {{eas.gated.missed_total_sd:.0f}}
destroyed buildings as intact (seeds {{eas.gated.totals}}), the ungated model with the same encoders
{{eas.two_branch_aug.missed_total:.0f}} ± {{eas.two_branch_aug.missed_total_sd:.0f}} ({{eas.two_branch_aug.totals}}). With ResNet-34 for SAR the
numbers are {{eas.gated_r34.missed_total:.0f}} ± {{eas.gated_r34.missed_total_sd:.0f}} (gated), {{eas.two_branch_aug_r34.missed_total:.0f}} ±
{{eas.two_branch_aug_r34.missed_total_sd:.0f}} (ungated) and {{eas.gated_nosup.missed_total:.0f}} ± {{eas.gated_nosup.missed_total_sd:.0f}}
(unsupervised gate). The gated models miss fewer on average in both pairs, but the seed-to-seed spread is as
large as the gaps, so **the gate gives no reliable building-level advantage**. Per-condition differences
are not stable either (an early single-seed reading of the ResNet-34 models, gate better with optical missing
and worse under speckle, did not hold over three seeds), so we do not claim them.
Coverage also differs between models (a model that flags more buildings naturally misses fewer), which adds noise.
Against augmented early fusion (seed 0 only) the two-branch models miss fewer destroyed buildings in most
conditions (e.g. speckle {{eam.gated.missed_d.sar_speckle_L1}} for the full model vs {{eam.baseline_aug.missed_d.sar_speckle_L1}}); with one
seed this is a hint, not a result.
The non-augmented models show the failure the project is about: under strong speckle early fusion and SAR only
flag almost nothing (coverage {{ea_base.cov.sar_speckle_L1:.0%}} and {{eam.sar_only.cov.sar_speckle_L1:.0%}}) and accept
{{ea_base.missed_d.sar_speckle_L1}} and {{eam.sar_only.missed_d.sar_speckle_L1}} destroyed buildings as intact —
**confidently wrong**. Augmentation, not the gate, is what removes this.

**Are the reasons right?**

{{table:reasons}}

Reasons that are read directly from a signal (SAR missing, optical missing, high speckle) are always correct.
"Optical conflict" is right {{ea.agree.optical_swap:.0%}} of the time for a wrong optical tile, and on clean data
the reason is "model uncertain" for {{ea.agree.clean:.0%}} of flagged buildings. **Misalignment is never
detected** ({{ea.agree.sar_shift_8:.0%}}): on clean validation tiles the correlation peak already lies at the
search boundary so often that the threshold ends at the maximum offset ({{ea.shift_max:.2f}} in units of 16 px).
Real BRIGHT SAR is only roughly aligned with optical even before our shift, and edge maps of optical and SAR
correlate weakly. Since shifts barely hurt accuracy (§5.2), we report this as a limitation instead of tuning on
test.

**Block visiting order.** Share of all destroyed buildings inside the top-ranked 10 % of blocks (random: 0.10).

{{table:blocks}}

On clean data, the top 10 % of blocks contain {{ea.top10.clean:.0%}} of all destroyed buildings. With SAR
missing the ranking degrades for both models (full {{ea.top10.sar_missing:.0%}}), which is again the case where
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

{{table:doubt}}

At the **same coverage** the doubt score accepts fewer destroyed buildings as intact in every seed and model we
analysed ({{doubt.gated.doubt_matched.missed_destroyed_sum:.0f}} vs {{doubt.gated.max_prob.missed_destroyed_sum:.0f}} for the
full model), and it changes the destroyed-class AURC from **worse than random** ({{doubt.gated.max_prob.mean_AURC_destroyed:.3f}}
vs a random reference of {{doubt.gated.random_AURC_destroyed:.3f}}) to clearly better ({{doubt.gated.doubt.mean_AURC_destroyed:.3f}}).
The top-probability rule fails here because most destroyed buildings are misclassified *confidently*; the doubt
score uses the evidence that they might be destroyed. The cost is that, at a fixed 20 % budget, it catches a
smaller share of all misclassified destroyed buildings ({{doubt.gated.doubt.mean_caught_20:.2f}} vs
{{doubt.gated.max_prob.mean_caught_20:.2f}}): it ranks the whole list better but is less sharp at the very top.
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
each add about two points and combine (best system: {{gated_long_ens.clean:.3f}} / {{gated_long_ens.corr:.3f}}); a learned
abstention score that reads the quality signals makes the field-team list much better at catching destroyed
buildings than the top probability. Negative results (no gain from
the gate, failed AURC criterion, worse than optical-only with SAR missing, no gain from the evidence gate
target, the optical fallback, the building-level loss or the speckle-aware SAR input) are reported as such.
The two sensors need different representations, as the CKA analysis shows, but on this already-filtered SAR
the network learns them from the raw amplitude better than from our hand-made SAR features.

**Success criteria (set before the final run).** S1 clean mIoU no more than 1 point below early fusion:
met ({{gated.clean:.3f}} vs {{baseline.clean:.3f}}). S2 consistent advantage on the corrupted grid: met against
early fusion in all seeds ({{gated.corr_seeds_min:.3f}}–{{gated.corr_seeds_max:.3f}} vs
{{baseline.corr_seeds_min:.3f}}–{{baseline.corr_seeds_max:.3f}}), **not** met against the augmented ungated
model. S3 destroyed-class AURC clearly better than random: **not met** with the planned top-probability rule; met
by the learned doubt score added afterwards (§6), which we report separately because it was not part of the plan. S4 lower ECE under corruption: met, but narrowly with the EfficientNet-B2 SAR branch (mean over the corruptions
{{gated.ece_corr:.3f}} vs {{baseline.ece_corr:.3f}} for early fusion; {{gated_r34.ece_corr:.3f}} with ResNet-34 for SAR).
S5 gate overhead below 10 %: met ({{bench.gated.gate_share:.1%}}).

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
