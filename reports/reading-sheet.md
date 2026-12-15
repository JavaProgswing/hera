# Reading sheet · SegGuidedNet

**First pass · 15 December 2026**  
Hasaan Maqsood and Saif Ur Rehman Khan. [SegGuidedNet, arXiv 2605.22572v1](https://arxiv.org/html/2605.22572v1). Preprint, 21 May 2026.

| Question | Findings from the paper |
| --- | --- |
| Problem (§1) | Small, visually ambiguous tumour components are hard to separate. A final segmentation loss alone does not explicitly train intermediate features to localise each component. |
| Prior work (§2) | The authors contrast single-model segmentation with ensembles and attention methods. Their proposed change is direct supervision of three maps. |
| Data (§3.1) | BraTS 2021 and BraTS 2023 GLI. The 2021 partition has 875 training, 125 validation and 251 held-out cases. Matching counts cannot establish identical case membership. |
| Method (§3.2) | A residual 3D U-Net shares its last decoder features between a four-class segmentation head and a parallel branch with three independent sigmoid maps for NCR, ED and ET. |
| Training (§§3.3–3.4) | Foreground Dice plus cross-entropy and 0.1 times mean binary cross-entropy for the three maps. Four-channel 128³ patches, batch two, AdamW, AMP, up to 50 epochs. Training favours tumour-centred crops. Evaluation uses centre crops. |
| Metrics (§3.5) | Region Dice and HD95 in mm, sensitivity, specificity and component Dice. The paper replaces undefined empty-surface distances with the maximum finite test-set HD95. Record any different convention explicitly. |
| Failures (§§4.5–5) | Small or diffuse necrotic areas were often missed. Some cases without annotated enhancement had very low ET Dice. |
| Reproducibility (§3.6 and declarations) | The manuscript points to a future code release. Check any available implementation and pin its revision before replication. |

### Reported results, separate from local experiments

Each evaluation used 251 held-out subjects. Region numbers below follow Tables 8 and 9. No model has been trained or scored in this workspace.

| Cohort | Mean Dice | WT Dice / HD95 | TC Dice / HD95 | ET Dice / HD95 |
| --- | ---: | ---: | ---: | ---: |
| 2021 | 0.905 | 0.935 / 3.30 mm | 0.906 / 3.40 mm | 0.873 / 3.97 mm |
| 2023 GLI | 0.897 | 0.931 / 4.25 mm | 0.902 / 3.82 mm | 0.859 / 5.12 mm |

### Critical reading

1. **What does the auxiliary head do?** The loss sends gradients into shared features during learning. Equation 2 shows a branch parallel to the segmentation head. With the backbone fixed, changing its output alone should leave segmentation logits unchanged. A plausible map cannot establish that the segmentation depended on it.
2. **What evidence is missing?** Compare matched runs with and without the auxiliary loss. Table 10 uses historical comparisons and even lists higher 2021 ET Dice for HNF-Netv2 (0.879 versus 0.873), despite the broader claim in the discussion.
3. **What would change our interpretation?** Centre cropping may omit peripheral lesions. Track full-volume sliding-window scores separately. Define empty-mask behaviour before evaluation. Report ET false positives on absent cases and their count alongside means.
4. **What should we reproduce first?** Train the baseline and auxiliary model on the same frozen partition, with identical augmentation and patch sampling. Compare validation results. Keep the held-out set closed until Day 14.

Raw BraTS 2021 ET is 4. The paper's 3 is the contiguous training index. The masks used in this project's plots are reference annotations.
