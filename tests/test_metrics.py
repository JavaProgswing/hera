import numpy as np
import pytest
from src.metrics import dice, hd95, sensitivity, specificity, case_metrics, EMPTY_HD95


def cube(shape, lo, hi):
    m = np.zeros(shape, dtype=bool)
    m[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return m


def test_dice_known_values():
    a = cube((10, 10, 10), (0, 0, 0), (2, 2, 2))      # 8 voxels
    b = cube((10, 10, 10), (0, 0, 0), (2, 2, 1))      # 4 voxels inside a
    assert dice(a, a) == 1.0
    assert dice(a, b) == pytest.approx(2 * 4 / 12)
    assert dice(a, ~a) == 0.0


def test_dice_empty_case_rule():
    empty = np.zeros((4, 4, 4), dtype=bool)
    full = cube((4, 4, 4), (0, 0, 0), (1, 1, 1))
    assert dice(empty, empty) == 1.0
    assert dice(full, empty) == 0.0 and dice(empty, full) == 0.0


def test_hd95_shift_and_empty_rule():
    a = cube((20, 20, 20), (5, 5, 5), (10, 10, 10))
    b = cube((20, 20, 20), (5, 5, 8), (10, 10, 13))   # shifted 3 voxels along X
    assert hd95(a, a) == 0.0
    assert hd95(a, b) == pytest.approx(3.0)
    assert hd95(a, b, spacing=(1, 1, 2)) == pytest.approx(6.0)
    empty = np.zeros_like(a)
    assert hd95(empty, empty) == 0.0
    assert hd95(a, empty) == EMPTY_HD95 and hd95(empty, a) == EMPTY_HD95


def test_sensitivity_specificity():
    gt = cube((4, 4, 4), (0, 0, 0), (2, 2, 2))        # 8 positives, 56 negatives
    pred = cube((4, 4, 4), (0, 0, 0), (2, 2, 1))      # 4 TP, 0 FP
    assert sensitivity(pred, gt) == 0.5
    assert specificity(pred, gt) == 1.0
    assert specificity(gt | cube((4, 4, 4), (3, 3, 3), (4, 4, 4)), gt) == pytest.approx(55 / 56)


def test_hd95_takes_the_worse_direction():
    gt = cube((40, 10, 10), (2, 2, 2), (6, 6, 6))
    pred = gt | cube((40, 10, 10), (30, 2, 2), (34, 6, 6))   # distant false-positive blob
    # Every GT surface point is matched exactly, so only pred -> GT sees the blob.
    assert hd95(pred, gt) > 20 and hd95(pred, gt) == hd95(gt, pred)


def test_undefined_rates_are_nan():
    empty = np.zeros((4, 4, 4), dtype=bool)
    assert np.isnan(sensitivity(empty, empty)) and np.isnan(specificity(~empty, ~empty))


def test_hd95_matches_monai():
    import torch
    from monai.metrics import compute_hausdorff_distance
    rng = np.random.default_rng(0)
    a = cube((24, 24, 24), (4, 4, 4), (14, 15, 16)) | (rng.random((24, 24, 24)) < 0.002)
    b = cube((24, 24, 24), (6, 5, 4), (17, 14, 18))
    ours = hd95(a, b)
    ref = compute_hausdorff_distance(torch.from_numpy(a[None, None]), torch.from_numpy(b[None, None]),
                                     include_background=True, percentile=95).item()
    assert ours == pytest.approx(ref, abs=1e-4)


def test_case_metrics_regions_and_ncr():
    gt = np.zeros((8, 8, 8), dtype=np.uint8)          # internal labels: 1 NCR, 2 ED, 3 ET
    gt[1:3, 1:3, 1:3] = 2
    gt[3:5, 3:5, 3:5] = 1
    gt[5:7, 5:7, 5:7] = 3
    m = case_metrics(gt, gt)
    assert set(m) >= {f'{r}_{k}' for r in ('WT', 'TC', 'ET', 'NCR') for k in ('dice', 'hd95', 'sens', 'spec')}
    assert all(m[f'{r}_dice'] == 1.0 for r in ('WT', 'TC', 'ET', 'NCR'))
    pred = gt.copy()
    pred[pred == 3] = 1                               # ET predicted as NCR
    m = case_metrics(pred, gt)
    assert m['WT_dice'] == 1.0 and m['TC_dice'] == 1.0 and m['ET_dice'] == 0.0
    assert m['NCR_dice'] == pytest.approx(2 * 8 / 24)
    no_et = gt.copy()
    no_et[no_et == 3] = 2
    assert case_metrics(no_et, no_et)['ET_dice'] == 1.0   # both empty
