import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.evaluate import score_case
from src.metrics import hd95

ROOT = Path(__file__).resolve().parents[1]


def example():
    gt = np.zeros((30, 40, 35), dtype=np.uint8)
    gt[5:20, 10:30, 8:25] = 2
    gt[8:15, 14:24, 10:20] = 1
    gt[10:13, 16:20, 12:16] = 3
    return gt, dict(shape_zyx=[155, 240, 240], origin_zyx=[50, 60, 70], crop_zyx=[30, 40, 35])


def test_ground_truth_as_prediction_scores_one_in_the_full_grid():
    gt, meta = example()
    row, pred = score_case(gt, gt, meta)
    assert pred.shape == (155, 240, 240) and row['et_absent'] == 0
    assert all(row[f'{r}_dice'] == 1 and row[f'{r}_hd95'] == 0 for r in ('WT', 'TC', 'ET', 'NCR'))


def test_et_absent_flag_and_false_alarm():
    gt, meta = example()
    no_et = np.where(gt == 3, 1, gt).astype(np.uint8)
    row, _ = score_case(gt, no_et, meta)
    assert row['et_absent'] == 1 and row['ET_dice'] == 0 and row['ET_hd95'] > 370


def test_hd95_does_not_depend_on_empty_space_around():
    a, b = np.zeros((12, 12, 12), bool), np.zeros((12, 12, 12), bool)
    a[0:5, 2:7, 2:7], b[1:6, 2:8, 3:7] = True, True        # a touches the border of the small grid
    assert hd95(a, b) == hd95(np.pad(a, 9), np.pad(b, 9))


def test_test_split_is_locked():
    run = subprocess.run([sys.executable, 'scripts/evaluate.py', '--config', 'configs/r0.yaml', '--ckpt', 'x',
                          '--out', 'x.csv', '--split', 'test'], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode != 0 and 'locked until Day 14' in run.stderr
