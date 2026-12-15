import numpy as np
import torch
from src.infer import sliding_window, paste_back, to_disk_xyz
from src.metrics import case_metrics


def label_echo(x):
    """Fake network: channel 0 carries the label; return its one-hot as logits."""
    lab = x[:, 0].round().long().clamp(0, 3)
    return torch.nn.functional.one_hot(lab, 4).permute(0, 4, 1, 2, 3).float() * 10


def synthetic_case(shape=(40, 50, 45)):
    rng = np.random.default_rng(0)
    y = np.zeros(shape, dtype=np.uint8)
    y[10:30, 10:40, 10:35] = 2
    y[15:25, 15:30, 15:25] = 1
    y[18:22, 18:26, 18:22] = 3
    y[rng.random(shape) < 0.01] = 3                  # scattered ET islands stress the blending
    return y


def test_sliding_window_gt_as_prediction_gives_dice_one():
    y = synthetic_case()
    x = torch.zeros((1, 4, *y.shape))
    x[0, 0] = torch.from_numpy(y.astype(np.float32))
    logits = sliding_window(label_echo, x, roi=(16, 16, 16), overlap=0.5)
    assert logits.shape == (1, 4, *y.shape)
    pred = logits.argmax(1)[0].numpy().astype(np.uint8)
    m = case_metrics(pred, y)
    assert all(m[f'{r}_dice'] == 1.0 for r in ('WT', 'TC', 'ET', 'NCR'))


def test_roi_larger_than_volume_is_padded_and_cropped_back():
    y = synthetic_case((12, 20, 9))
    x = torch.zeros((1, 4, *y.shape))
    x[0, 0] = torch.from_numpy(y.astype(np.float32))
    pred = sliding_window(label_echo, x, roi=(16, 16, 16)).argmax(1)[0].numpy()
    np.testing.assert_array_equal(pred, y)


def test_paste_back_restores_full_grid_and_disk_codes():
    full = np.zeros((155, 240, 240), dtype=np.uint8)
    full[60:80, 100:130, 90:120] = 2
    full[65:75, 105:125, 95:110] = 3
    origin, crop = (50, 90, 80), (40, 60, 60)
    cropped = full[50:90, 90:150, 80:140]
    meta = dict(shape_zyx=[155, 240, 240], origin_zyx=list(origin), crop_zyx=list(crop))
    restored = paste_back(cropped, meta)
    assert restored.shape == (155, 240, 240)
    assert case_metrics(restored, full)['WT_dice'] == 1.0
    disk = to_disk_xyz(restored)
    assert disk.shape == (240, 240, 155) and set(np.unique(disk)) == {0, 2, 4}
    np.testing.assert_array_equal(disk.transpose(2, 1, 0) == 4, full == 3)
