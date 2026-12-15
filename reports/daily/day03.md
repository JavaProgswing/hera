# BraTS · Day 3 report

**15 December 2026 (done early, plan date 16 Dec)** · Hours worked: ___ (enter actual) · GPU: 0.026 h (overfit smoke test)

**Status · Day 3 gate met.** All tests pass. The overfit smoke test passes (mean Dice 0.806 ≥ 0.80). The augmented-patch picture looks right.

## Work completed

- `src/datasets.py`: cached arrays → MONAI dictionaries. Training pipeline: pad short axes to 128, tumour-biased random 128³ crop (p = 0.8), flips on 3 axes, 90° in-plane rotations, light elastic (p = 0.1), intensity scale/shift, Gaussian noise, blur, channel dropout (zero one MRI sequence, p = 0.1).
- `src/metrics.py`: Dice, HD95 (mm), sensitivity, specificity for WT, TC, ET and NCR. Empty-case rules: Dice 1 if both empty, 0 if one empty; HD95 0 mm if both empty, 373.13 mm (grid diagonal) if one empty. Tested on synthetic masks with known answers.
  Corrected later the same day: HD95 is the larger of the two directed 95th percentiles (as in the reference, equal to MONAI's); sensitivity and specificity are NaN when undefined.
- Background patches are centred on brain, not on air. This was changed after the smoke test below; the Day 4 overfit test ran with it.
- `src/infer.py`: sliding window (ROI 128³, overlap 0.5, Gaussian), paste-back into the 240×240×155 grid, export with raw code 4 in NIfTI X,Y,Z order. Test: ground truth as prediction gives Dice 1.0 for every region.
- `src/config.py`, `configs/base.yaml`, `configs/smoke.yaml`: YAML configs; a run file overrides only what it changes.
- `scripts/train.py`: AMP, grad-clip 1.0, cosine LR, best + last checkpoints, resume, TensorBoard, per-epoch sliding-window Dice on fixed validation cases, early stopping.
- `scripts/overfit.py`, `scripts/visualise_patches.py`; figure in reports/figures/aug-patches.png (local only).

## Numbers

Smoke test: MONAI SegResNet (16 init filters), 4 training cases, 200 steps, batch 1, patch 128³, AMP, lr 1e-3 cosine, no augmentation. Peak GPU memory 2,659 MiB. Time 0.026 h.

| Region | Mean Dice over 4 cases (same cases as training) |
| --- | ---: |
| WT | 0.904 |
| TC | 0.817 |
| ET | 0.696 |
| NCR | 0.000 |
| **Mean (WT, TC, ET)** | **0.806** |

NCR Dice was 0 on all four cases: the network never predicted NCR. 88 % of true NCR voxels were labelled ET and 12 % ED (confusion matrix on the 4 cases). This matches the reference's stated weakness (NCR is the hardest region) and is what HCH + Focal-Tversky target. Re-check NCR on R0 after full training.

## Problems and fixes

- A TensorFlow build that disagrees with the installed protobuf crashed TensorBoard's import. Our scripts hide TensorFlow so TensorBoard uses its own TF-free writer; nothing was uninstalled.
- Three CUDA "out of memory" failures with ~4 GB of GPU memory free. Cause: Windows system commit was exhausted (browser, Steam, Slicer; C: too full to grow the page file). Closing them freed 6 GB and the run passed. DataLoader workers set to 0 for the smoke test.

## Understanding check (rewrite in your own words)

- **Empty-case Dice rule:** …
- **Overlap 0.5 and Gaussian weighting:** …
- **Wrong orientation in the overlay:** …

## Blockers and next three steps

1. Hardware: RTX 3050 6 GB laptop. SegResNet at 128³ batch 1 used 2.7 GB; R0 at batch 2 probably needs 96³ patches. Agree the compute budget with the lead (playbook fallback: 96³, 30 epochs, R0/R1/R3/R5).
2. ResUNet3D spec: 32-64-128-256 + bottleneck 320 with two 3×3×3 convs per block is ~16.9 M parameters, not 7.8 M. Confirm the block design in SegGuidedNet before writing R0.
3. Day 4: literature pass 2 → one-page spec, ResUNet3D + Dice/CE loss tests, overfit 8 cases, throughput benchmark, launch R0.
