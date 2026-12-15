# Day 1 · What the model needs to learn

## Project summary in five lines

1. We want a 3D model to outline a glioma and its subregions from four MRI scans of the same brain.
2. We will compare a standard residual U-Net with SegGuidedNet to see what the existing attention method contributes.
3. HERA-Net will constrain the enhancing region to lie inside the core, and the core inside the whole tumour.
4. We will test whether decoder gates, an enhancement-presence prediction and a loss that penalises missed tissue improve the masks.
5. We will compare matched runs with Dice and HD95, report failures and demonstrate the overlays and uncertainty in a research app.

## The benchmark paper

Baid et al., [The RSNA-ASNR-MICCAI BraTS 2021 Benchmark](https://arxiv.org/abs/2107.02314), abstract and §§2.1–2.3. The benchmark brings together scans from multiple institutions. Task 1 assigns a tissue label to each voxel. Task 2 predicts MGMT promoter methylation status. This project uses Task 1 only.

The paper describes a challenge cohort of 2,000 cases. Our labelled training archive contains 1,251. Do not count the two extra single-case downloads as extra patients. The scans are aligned, resampled to 1 mm isotropic spacing and skull-stripped. Four intensities at one location become four input channels. The fifth file is the target mask and must never be included in the inputs.

## How to read the four scans

A glioma is a tumour arising from glial cells in the central nervous system. See the [NCI definition](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/glioma). An MRI voxel is one small 3D sample, here 1 mm³. A bright voxel means different things on different sequences. Compare corresponding anatomy instead of comparing absolute intensity values.

| Sequence | What to look for |
| --- | --- |
| T1 | Baseline anatomy before contrast. Identify the ventricles and brain tissue first. |
| T1ce, also called T1Gd | Compare with T1. Gadolinium shortens T1 where contrast accumulates, making enhancement more visible on the T1-weighted scan. |
| T2 | Water-rich regions often look bright, including cerebrospinal fluid and oedema. |
| FLAIR | Suppresses much of the free fluid signal. Look at how dark the ventricles become while abnormal signal around the core can remain bright. |

## What each label means

**0 · Background.** This is everything outside the annotated tumour regions. It includes ordinary brain tissue and the empty area outside the brain. Predicting zero everywhere can score high voxel accuracy while missing the tumour entirely.

**1 · NCR, necrotic tumour core.** This part of the core often looks relatively dark on T1ce and can lie within a brighter rim. Look for the inner region alongside the other sequences. A dark patch alone is insufficient to determine its label. NCR contributes to both the tumour core and whole tumour.

**2 · ED, peritumoral oedematous or infiltrated tissue.** This region often appears bright on T2 and FLAIR and may extend well beyond the core. It can include both oedema and infiltrated tissue. It counts towards whole tumour but is excluded from tumour core and enhancing tumour.

**4 · ET, enhancing tumour.** This is tissue with visible enhancement after contrast. Compare T1ce with the pre-contrast T1 image at the same coordinates. Enhancement may be faint, patchy or entirely absent. A missing ET region can be a legitimate ground-truth mask.

## One example to remember

Imagine four neighbouring voxels with raw labels [0, 1, 2, 4]. The masks below are computed from the same reference image.

| Mask | Included labels | Binary result | Count |
| --- | --- | --- | --- |
| Whole tumour (WT) | 1, 2, 4 | 0 1 1 1 | 3 |
| Tumour core (TC) | 1, 4 | 0 1 0 1 | 2 |
| Enhancing tumour (ET) | 4 | 0 0 0 1 | 1 |

Every ET voxel belongs to TC and every TC voxel belongs to WT by definition. That is why the regions are nested even if a slice looks irregular. The proposed hierarchy uses q₁, q₁q₂ and q₁q₂q₃ with each q between zero and one. Each multiplication can only preserve or reduce the probability. The raw labels themselves are mutually exclusive.

**Where did 3 go?** No raw BraTS 2021 voxel should have value 3. For a four-class model we temporarily convert 4 to index 3, so the output channels have contiguous indices 0 through 3. Reverse the conversion before writing a BraTS label map.

## How to judge a prediction

- Dice measures overlap. If a model predicts 90 voxels, the reference contains 110 and they share 80, Dice = 2 × 80 / (90 + 110) = 0.80. Higher is better. The playbook assigns 1 for two empty masks and 0 when only one is empty.
- HD95 measures near-worst surface separation in millimetres using the 95th percentile of surface distances. Lower is better. Document the handling of empty surfaces separately. A Dice convention alone does not specify an HD95 convention.
- Sensitivity measures how much real tumour the model finds. Specificity measures how much of the negative region stays negative. Report scores per region.
- Keep the internal 875 / 125 / 251 split fixed across runs, use seed 42, and keep test evaluation locked until Day 14. The audit covers metadata and reference masks only. No model has been scored.

## Five-minute self-check

Open results/review.html locally, turn off the overlay and pick the same slice in all four panels. Find the ventricles on T2 and FLAIR. Compare T1 with T1ce, predict where the enhancement should be, then switch labels on. Move several slices. In the third case, try to explain how there can be a tumour core even when ET is empty.

Sources include the [benchmark paper, pp. 5–6 and 13](https://arxiv.org/pdf/2107.02314), Puvima 14-day playbook §§1–4 and 6–9. These are research labels, not a diagnostic guide.
