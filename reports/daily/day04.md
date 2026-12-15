# BraTS · Day 4 report

**15 December 2026 (done early, plan date 17 Dec)** · Hours worked: ___ (enter actual) · GPU: 0.04 h (overfit test) plus the benchmark

**Status · Day 4 gate partly met.** R0 is built, tested and passes the overfit test (mean Dice 0.951, needed 0.85). `evaluate.py` works on that checkpoint. **Full R0 training is not started:** it needs the lead's decision on compute first.

## Work completed

- `reports/r0-spec.md`: one-page spec, paper against ours, two open decisions.
- `src/models/resunet3d.py`, `src/losses.py`: R0 and Dice + cross-entropy, with tests (shapes, gradients, parameter count, loss equal to MONAI).
- `scripts/evaluate.py`: whole-volume scoring in the original grid, per-case CSV with ET-absent flag, NIfTI export. Test split locked behind `--unlock-test`.
- A true label exported by our pipeline equals the original BraTS file voxel for voxel, with the same affine.
- `scripts/benchmark.py`: speed and memory, `reports/benchmark_r0.csv`.
- 41 tests pass.

## Numbers

Overfit test: 8 training cases, 300 steps, batch 1, patch 96³, lr 1e-3, no augmentation or dropout. Scored on the same 8 cases, so this shows that the code works, not how good the model is.

| Region | Dice | HD95 (mm) |
| --- | ---: | ---: |
| WT | 0.953 | 16.7 |
| TC | 0.961 | 9.7 |
| ET | 0.939 | 8.7 |
| NCR | 0.792 | 3.2 |

The high mean HD95 comes mainly from two cases with small false islands far from the tumour (WT HD95 64 and 54 mm).

| Full R0 (16.85 M), batch 2 | Result |
| --- | --- |
| Patch 128³ | out of GPU memory |
| Patch 96³ | 2,652 MiB, 0.45 s per step |
| Loading and augmenting | about 0.8 s per patient, against 0.23 s on the GPU |
| Estimated time, 96³ | about 13 h for 50 epochs, 8 h for 30 epochs, per run |

## Problems

- The overfit test was planned with batch 2 but crashed: system memory ran out (the process needs about 6.4 GB). Batch 1 needs about 5.0 GB and passed.
- C: has about 0.3 GB free, so Windows cannot enlarge its page file.
- About half of the loading time is reading the cache from a USB hard disk.

## Decisions needed from the lead

1. GPU: a larger one, or the playbook fallback (96³, 30 epochs, R0/R1/R3/R5)?
2. Parameter count: follow the paper's text (16.85 M) or its table (about 7.8 M, smaller widths)?

## Understanding check (rewrite in your own words)

- **InstanceNorm with batch size 2:** …
- **Residual projection when channels change:** …
- **Background excluded from Dice:** …

## Next three steps

1. Get the two decisions, then launch R0.
2. Day 5: SegAttentionGate (R1) and its tests.
3. Day 5: literature survey and novelty claim v1.
