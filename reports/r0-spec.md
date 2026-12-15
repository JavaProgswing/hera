# R0 specification

Source: SegGuidedNet, arXiv 2605.22572v1, Section 3.2 to 3.5. R0 is its backbone **without** the attention gate. The gate is R1 (Day 5).

| Item | Paper | Our R0 |
| --- | --- | --- |
| Input / output | 4 MRI channels / 4 classes, softmax | same |
| Encoder | 4 blocks, 32-64-128-256, 2×2×2 max-pool after each | same |
| Bottleneck | 320 channels | same |
| Decoder | 2×2×2 transposed conv, concatenated skip, residual block | same |
| Block | two 3×3×3 convs, InstanceNorm, LeakyReLU 0.01, 1×1×1 projection if channels change | same |
| Dropout / init | 0.1 / Kaiming normal | same |
| Loss | Dice (mean of NCR, ED, ET; ε = 1e-5) + cross-entropy | same, equals MONAI's to 1e-5 |
| Optimiser | AdamW 1e-4, weight decay 1e-5, cosine to 1e-6, clip 1.0 | same |
| Batch / epochs | 2 / 50, early stopping patience 20 | same, stop on validation Dice instead of loss |
| Patch | 128³ | **96³ proposed** (128³ batch 2 does not fit in 6 GB) |
| Test volumes | centre crop | **full volume**, sliding window, overlap 0.5, Gaussian |
| Parameters | about 7.8 M (table) | **16.85 M** (from the text) |

**Our reading where the paper is not explicit:** dropout sits between the two convolutions and switches off whole channels; the second activation comes after the shortcut is added.

## Decisions for the lead

1. **Parameter count.** The paper's text gives 16.8 M, its table says about 7.8 M. One conv per block gives 9.4 M, added skips 14.3 M, both together 6.9 M. No reading gives 7.8 M, so the playbook's "within 10 %" check cannot pass with the published widths. Suggestion: follow the text (16.85 M). Alternative: widths 22-44-88-176, bottleneck 220 = 7.97 M.
2. **Compute.** See `benchmark_r0.csv` and `daily/day04.md`. The choice applies to all runs.
