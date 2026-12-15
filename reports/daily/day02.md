# BraTS · Day 2 report

**15 December 2026** · Hours worked: ___ (enter actual) · CPU: in-memory pass 355.27 s, persistent cache 845.73 s · GPU: 0 h

**Status · Day 2 gate met. Cache complete, split frozen, EDA numbers below.** All 1,251 cases passed the transformation and tumour-count checks. The persistent cache on D holds 1,251 cases (2,502 arrays, 34.221 GiB including metadata); scripts/cache_check.py matched every label count against the audit CSV (reports/cache-receipt.json). No model was trained or evaluated.

## Work completed

- Executed Day2-EDA.ipynb using the verified 1,251-row CSV. Plotted WT, TC and ET volumes, class proportions and distributions of per-scan mean intensity for each modality. Logarithmic bins preserve the long intensity tails.
- Read SegGuidedNet v1 and recorded the protocol, limitations and results in reports/reading-sheet.md. A supervised branch can affect shared features in training even if its maps do not control segmentation at inference.
- Created the subject split with seed 42 in commit 2eae422. The file is read-only and byte-identical to the Git object. Its SHA-256 is f2688d33c63ca9df725ed29246a87eb70a5bac9740aaa67d7de5b352c54c0fdc.
- Applied a shared nonzero MRI mask, tight crop and per-channel standardisation. Recorded crop origin, original shape and affine. Converted ET 4 to 3 for training. No annotated voxel was outside the proxy mask.
- Checked 12 random training subjects across all four modalities. Reloaded three float16 images and uint8 masks, verified array equality, shape, counts and standardisation. The six arrays occupy 91,072,146 bytes, or 91,073,514 bytes including metadata.
- Found 100 crops with at least one axis below 128. Added a tested padding helper in src/patches.py. Apply it when loading patches, then remove padding before restoring the crop. Twelve tests passed. A pyreadline3 shutdown warning occurred after pytest succeeded.

## Split and measurements

| Partition | Cases | ET present | ET absent |
| --- | ---: | ---: | ---: |
| Train | 875 | 852 | 23 |
| Validation | 125 | 122 | 3 |
| Test | 251 | 244 | 7 |
| Total | 1,251 | 1,218 | 33 |

~~~csv
cases,WT_voxels,grid_voxels,mask_voxels,WT_grid_pct,WT_mask_pct,ET_absent,cache_pairs_verified
1251,120055496,11168928000,1848089530,1.074906,6.496195,33,3
~~~

Median WT was 89.3 mL, TC 28.3 mL and ET 17.3 mL. The underlying voxel volume is 1 mm³. The notebook pools voxel counts across subjects.

## Three difficult training examples

Rows refer to the local reports/figures/qa-12.png. Individual identifiers and scans stay local. The displayed slice maximises WT area. Volumes use all slices.

| Row | Observation | What to inspect next |
| --- | --- | --- |
| 9 | 0.126 mL ET beside 160.981 mL ED | Check small enhancing islands on T1ce. A high WT Dice could hide missed ET. |
| 6 | 1.231 mL ET and 0.188 mL NCR with 93.779 mL ED | Check neighbouring slices. A single large WT slice can miss the tiny core. |
| 4 | 0 mL ET with 24.514 mL NCR | Inspect whether a future model falsely predicts enhancement in a genuine ET-absent mask. |

## Understanding check

**Why standardise inside the brain mask?** Most of the grid is zero padding. Including it shifts the mean towards zero and changes the standard deviation with the amount of empty space. Use a separate mean and standard deviation for each sequence within that subject's MRI-derived mask. Leave exterior voxels at zero. The tumour annotation never defines this mask.

**Why stratify by ET presence?** Only 33 subjects, about 2.64%, have no ET. Stratification spreads these examples across all partitions so false positives are measurable. Three validation examples still give an unstable estimate. Always show the count.

**What fraction is tumour?** The reference labels 1, 2 and 4 occupy 1.0749% of the full grid and 6.4962% of the MRI-derived brain mask. Both use the same tumour count. The nonzero mask is an approximation of brain extent.

## Blockers and next three steps

1. Done: the project moved to D:\Puvima Internship\hera and the persistent cache was written to D:\Datasets\BraTS2021\HERA-cache and verified (2,502 arrays). The first verification attempt ran out of system RAM while another job was running; a sequential rerun passed.
2. MONAI 1.6.2 and SimpleITK are now installed in the system Python 3.12 (Conda still not set up). Codex implemented the Day 1–2 scripts; Claude Code finished the cache run and the Day 3 code.
3. Confirm training hardware with the lead, then exercise the training loader and unit-test metrics on synthetic masks. Keep the test set sealed for evaluation until Day 14.
