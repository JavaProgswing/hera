# BraTS · Day 1 report — setup and data audit

**15 December 2026** · Day 1 catch-up · Personal hours to be entered by the intern · Measured GPU loop 0.000375 GPU-hours

**Status — partially complete.** The full training archive passed the automated checks. The specified Conda environment and authenticated Claude Code exercise remain open. The Slicer check was completed on follow-up. No training job is queued.

## Completed

- Reviewed playbook §§1–4 and the [BraTS 2021 benchmark](https://arxiv.org/abs/2107.02314). See [five-line summary, sequence guide and label notes](../study-notes.md).
- Initialised the project structure and CLAUDE.md. Wrote tests before implementing the raw label conversion and region masks. Commit 664f638.
- Ran the CUDA check, streamed the original training archive and verified every output row. Commit e6cccb3. Local case-level output is results/data_audit.csv. See [aggregate verification](../audit-summary.json) and [GPU log](../gpu_log.csv).
- Loaded three four-sequence cases and their expert masks into a local axial viewer. Checked the overlays, slice navigation and a case with no enhancing tumour. This is preliminary visual QA.
- Eight tests passed, including label round-trip, invalid inputs, region nesting, missing and corrupt data, and folder versus archive handling. The system Python emitted an unrelated pyreadline3 shutdown warning after pytest exited successfully.

## Measurements

| Check | Result |
| --- | --- |
| Training archive | 1,251 unique case folders, 6,255 expected files. All 1,251 passed in 213.57 seconds. |
| Geometry | 240 × 240 × 155, 1 mm isotropic, LPS orientation throughout. The five grids agreed within each case. |
| Labels | Only 0, 1, 2 and 4 observed. All four present in 1,180 cases. 33 cases have no label 4, including six with only 0 and 2. |
| Smoke test | RTX 3050 Laptop 6 GB, driver 617.71, PyTorch 2.11.0+cu128, CUDA available. |
| Protocol | Batch 2, 4 channels, 128³, one 4-to-8-channel 3³ convolution, FP16 autocast, forward and backward, 3 warm-ups and 15 synchronised measurements. No optimiser. |
| Speed and memory | Mean 0.048755 s, median 0.048777 s. Peak PyTorch allocation 800.01 MiB, peak reserved 1,030 MiB. This is not the training footprint. |
| Model metrics | No Dice or HD95 yet. No training, split creation or test evaluation. |

~~~csv
date,gpu,torch,cuda,shape,out_channels,kernel,amp,warmup,iterations,mean_sec,median_sec,peak_allocated_MiB,peak_reserved_MiB,loop_sec,gpu_hours
2026-12-15,NVIDIA GeForce RTX 3050 6GB Laptop GPU,2.11.0+cu128,12.8,2x4x128x128x128,8,3,fp16,3,15,0.048755,0.048777,800.01,1030.0,1.3494,0.00037484
~~~

## Understanding check

**Why are the three regions nested?** ET contains label 4. Adding necrosis gives the core, labels 1 and 4. Adding surrounding oedematous or infiltrated tissue gives the whole tumour, labels 1, 2 and 4. Every enhancing voxel is therefore in the core and the whole tumour.

**Which sequence shows enhancement and why?** T1ce is taken after gadolinium. Where contrast accumulates it shortens T1 and increases signal on T1-weighted images. Compare with pre-contrast T1 to see the change.

**What does 3 mean?** It has no place in the raw 2021 masks. It is our internal class index for enhancing tumour. Convert it back to 4 when exporting.

## Follow-up and blockers

1. Python 3.12.10 with nibabel 5.5.0 and CUDA PyTorch handled the checks. Conda was unavailable and the available package index returned no MONAI or SimpleITK builds. Use the D-drive setup in [README](../../README.md) to finish the Python 3.11 environment and verify imports. C drive had under 1 GB free.
2. Completed on follow-up. Slicer 5.12.4 loaded 15 volumes in a fresh headless session and verified the grids and raw label counts against the audit. Settings-write warnings did not affect file reads. SimpleITK 2.5.5 is available inside Slicer.
3. Claude Code 2.1.209 was installed but reported signed out. The label and audit work was performed with Codex. No successful or failed Claude prompts to report yet. Run the synthetic exercise in the README and log the real outcome.
4. Request a lab or cloud GPU with at least 24 GB VRAM and 100 GB disk by Day 3. If unavailable, confirm the reduced 96³ plan with the lead before changing the protocol.

## Next three steps after setup

1. Chart WT, TC and ET volumes and verify the 33 ET-absent cases in the EDA notebook.
2. Review a seeded sample of 12 cases with overlays and identify challenging examples.
3. Validate preprocessing on a small subset, then prepare the fixed stratified split. Keep test evaluation locked until Day 14.
