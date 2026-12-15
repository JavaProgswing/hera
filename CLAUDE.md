# HERA-Net on BraTS 2021

Puvima intern project. Python 3.11, PyTorch, MONAI. Tensor order (B,C,D,H,W). Seed 42.
- Preserve raw labels 0 background, 1 NCR, 2 ED, 4 ET. Only training arrays use 3 for ET. Restore 4 on export.
- Never modify data/raw or data/split.json. Never evaluate the test split before Day 14. Never upload images or case records.
- Plan first. Write tests first. Run pytest -q before each commit. Keep functions below 60 lines.
- Read training hyperparameters from configs/*.yaml. Avoid magic numbers.
- Use nohup and logs/ for long jobs on Linux. Record GPU hours in reports/gpu_log.csv.
- Dice for two empty masks is 1. For exactly one empty mask it is 0. Report HD95 in mm.
- Ask before assuming a medical imaging convention. Explain decisions and stop for review before long jobs.
