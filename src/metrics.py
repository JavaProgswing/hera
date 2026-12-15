"""Segmentation metrics on boolean masks and internal label maps (0 bg, 1 NCR, 2 ED, 3 ET).

Empty-case rules, identical for every model:
- Dice: both masks empty -> 1.0; exactly one empty -> 0.0.
- HD95: both empty -> 0.0 mm; exactly one empty -> EMPTY_HD95 mm, the diagonal of the
  240 x 240 x 155 BraTS grid at 1 mm (the largest distance possible in the volume).
  Otherwise the larger of the two directed 95th percentiles (SegGuidedNet equation 8).
- Sensitivity with no positives, and specificity with no negatives, are undefined: NaN.
  Average them with np.nanmean and report how many cases were defined.
"""
import numpy as np
from scipy import ndimage

EMPTY_HD95 = float(np.sqrt(240 ** 2 + 240 ** 2 + 155 ** 2))
REGIONS = ('WT', 'TC', 'ET', 'NCR')


def dice(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    total = pred.sum() + gt.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, gt).sum() / total)


def _surface(mask):
    return mask & ~ndimage.binary_erosion(mask)


def hd95(pred, gt, spacing=(1.0, 1.0, 1.0)):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return EMPTY_HD95
    # All surface points lie in the joint bounding box, so cropping keeps every distance exact.
    box = ndimage.find_objects((pred | gt).astype(np.uint8))[0]
    pred, gt = pred[box], gt[box]
    sp, sg = _surface(pred), _surface(gt)
    to_gt = ndimage.distance_transform_edt(~sg, sampling=spacing)
    to_pred = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return float(max(np.percentile(to_gt[sp], 95), np.percentile(to_pred[sg], 95)))


def sensitivity(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    positives = gt.sum()
    return float('nan') if positives == 0 else float((pred & gt).sum() / positives)


def specificity(pred, gt):
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    negatives = (~gt).sum()
    return float('nan') if negatives == 0 else float((~pred & ~gt).sum() / negatives)


def region_masks(label):
    """Internal label map -> dict of boolean WT, TC, ET and NCR masks."""
    label = np.asarray(label)
    return dict(WT=label > 0, TC=(label == 1) | (label == 3), ET=label == 3, NCR=label == 1)


def case_metrics(pred_label, gt_label, spacing=(1.0, 1.0, 1.0)):
    """Dice, HD95 (mm), sensitivity and specificity for every region of one case."""
    p, g = region_masks(pred_label), region_masks(gt_label)
    out = {}
    for r in REGIONS:
        out[f'{r}_dice'] = dice(p[r], g[r])
        out[f'{r}_hd95'] = hd95(p[r], g[r], spacing)
        out[f'{r}_sens'] = sensitivity(p[r], g[r])
        out[f'{r}_spec'] = specificity(p[r], g[r])
    return out
