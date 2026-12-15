import json

import numpy as np
import pytest
import torch

from src.config import load_config
from src.datasets import case_records, build_transforms, cached_ids


def fake_cache(folder, key='BraTS2021_00001', shape=(20, 24, 22)):
    folder.mkdir(parents=True, exist_ok=True)
    y = np.zeros(shape, dtype=np.uint8)
    y[8:12, 10:14, 9:13] = 2
    y[9:11, 11:13, 10:12] = 3
    x = np.random.default_rng(0).standard_normal((4, *shape)).astype(np.float16)
    np.save(folder / f'{key}_image.npy', x)
    np.save(folder / f'{key}_label.npy', y)
    (folder / f'{key}.json').write_text(json.dumps(dict(crop_zyx=list(shape))))
    return key, x, y


def cfg(patch, pos=0.8, augment=True):
    return dict(seed=42, data=dict(patch=list(patch), pos_fraction=pos, augment=augment))


def test_records_and_inventory(tmp_path):
    key, _, _ = fake_cache(tmp_path)
    assert cached_ids(tmp_path) == [key]
    rec = case_records(tmp_path, [key])
    assert rec[0]['id'] == key and rec[0]['image'].endswith('_image.npy')
    with pytest.raises(FileNotFoundError):
        case_records(tmp_path, ['BraTS2021_99999'])


@pytest.mark.parametrize('augment', [False, True])
def test_patch_shapes_and_dtypes(tmp_path, augment):
    key, _, _ = fake_cache(tmp_path)
    t = build_transforms(cfg((16, 16, 16), augment=augment), train=True)
    out = t(case_records(tmp_path, [key])[0])
    out = out[0] if isinstance(out, list) else out
    assert out['image'].shape == (4, 16, 16, 16) and out['image'].dtype == torch.float32
    assert out['label'].shape == (1, 16, 16, 16)
    assert set(torch.unique(out['label']).tolist()) <= {0, 1, 2, 3}


def test_short_axes_are_padded_to_patch(tmp_path):
    key, _, _ = fake_cache(tmp_path, shape=(10, 24, 22))
    t = build_transforms(cfg((16, 16, 16), augment=False), train=True)
    out = t(case_records(tmp_path, [key])[0])
    out = out[0] if isinstance(out, list) else out
    assert out['image'].shape == (4, 16, 16, 16)


def test_positive_crops_contain_tumour(tmp_path):
    key, _, _ = fake_cache(tmp_path, shape=(40, 40, 40))
    t = build_transforms(cfg((8, 8, 8), pos=1.0, augment=False), train=True)
    rec = case_records(tmp_path, [key])[0]
    for seed in range(10):
        t.set_random_state(seed)
        out = t(dict(rec))
        out = out[0] if isinstance(out, list) else out
        assert (out['label'] > 0).any()


def test_background_crops_are_centred_on_brain(tmp_path):
    key, x, y = fake_cache(tmp_path, shape=(60, 60, 60))
    x[:] = 0
    x[:, 5:15, 5:15, 5:15] = 1                        # small brain, the rest is air
    np.save(tmp_path / f'{key}_image.npy', x)
    t = build_transforms(cfg((8, 8, 8), pos=0.0, augment=False), train=True)
    rec = case_records(tmp_path, [key])[0]
    for seed in range(20):
        t.set_random_state(seed)
        out = t(dict(rec))[0]
        assert (out['image'] != 0).any() and 'brain' not in out


def test_eval_transform_keeps_full_crop(tmp_path):
    key, x, y = fake_cache(tmp_path)
    out = build_transforms(cfg((16, 16, 16)), train=False)(case_records(tmp_path, [key])[0])
    assert out['image'].shape == x.shape
    np.testing.assert_array_equal(out['label'][0].numpy(), y)


def test_config_inheritance(tmp_path):
    (tmp_path / 'base.yaml').write_text('seed: 1\noptim: {lr: 0.1, weight_decay: 0.2}\n')
    (tmp_path / 'run.yaml').write_text('base: base.yaml\noptim: {lr: 0.5}\n')
    c = load_config(tmp_path / 'run.yaml')
    assert c == dict(seed=1, optim=dict(lr=0.5, weight_decay=0.2))
