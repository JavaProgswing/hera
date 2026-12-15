"""Score a checkpoint on whole volumes, in the original 240 x 240 x 155 grid.

    python scripts/evaluate.py --config configs/r0.yaml --ckpt runs/r0/best.pt --out results/r0_val.csv
Add --nifti <folder> to save predictions with raw BraTS codes. The test split needs --unlock-test (Day 14).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import available
from src.config import load_config
from src.datasets import build_transforms, case_records
from src.engine import build_model, mean_dice
from src.infer import paste_back, save_nifti, sliding_window
from src.metrics import case_metrics


def score_case(pred_crop, gt_crop, meta):
    """Put prediction and truth back into the full grid, then score."""
    pred, gt = paste_back(pred_crop, meta), paste_back(gt_crop, meta)
    return dict(et_absent=int(not (gt == 3).any()), **case_metrics(pred, gt)), pred


def evaluate_split(cfg, model, ids, device, nifti=None):
    load, e, rows = build_transforms(cfg, train=False), cfg['eval'], []
    model.eval()
    for i, rec in enumerate(case_records(cfg['cache_dir'], ids)):
        d, meta = load(rec), json.loads(Path(rec['meta']).read_text())
        logits = sliding_window(model, d['image'][None].to(device), roi=e['roi'], overlap=e['overlap'],
                                amp=cfg['train']['amp'])
        row, pred = score_case(logits.argmax(1)[0].cpu().numpy().astype(np.uint8), d['label'][0].numpy(), meta)
        rows.append(dict(id=rec['id'], **row))
        if nifti:
            save_nifti(pred, meta, Path(nifti) / f'{rec["id"]}_pred.nii.gz')
        print(f'{i + 1}/{len(ids)}', flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    p.add_argument('--limit', type=int)
    p.add_argument('--nifti')
    p.add_argument('--unlock-test', action='store_true')
    a = p.parse_args()
    if a.split == 'test' and not a.unlock_test:
        p.error('The test split is locked until Day 14. Use --split val.')
    cfg = load_config(a.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device)['model'])
    if a.nifti:
        Path(a.nifti).mkdir(parents=True, exist_ok=True)
    start = time.time()
    rows = evaluate_split(cfg, model, available(cfg, a.split)[:a.limit], device, a.nifti)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in ('WT', 'TC', 'ET', 'NCR'):
        print(f'{r:<4} Dice {np.mean([x[r + "_dice"] for x in rows]):.3f}  HD95 {np.mean([x[r + "_hd95"] for x in rows]):.1f} mm')
    print(f'{len(rows)} {a.split} cases, {sum(x["et_absent"] for x in rows)} without ET, mean Dice {mean_dice(rows):.3f}, '
          f'{(time.time() - start) / len(rows):.1f} s per case -> {a.out}')


if __name__ == '__main__':
    main()
