"""Cached BraTS arrays -> MONAI dictionaries and augmentation pipelines.

Cache layout per case: <id>_image.npy float16 (4,Z,Y,X) in T1,T1ce,T2,FLAIR order,
<id>_label.npy uint8 (Z,Y,X) with internal labels 0 bg, 1 NCR, 2 ED, 3 ET, and <id>.json.
"""
import json
from pathlib import Path

import numpy as np
import torch
from monai import transforms as T


def cached_ids(cache_dir):
    """Cases whose metadata exists. The writer saves the JSON last, so these are complete."""
    return sorted(p.stem for p in Path(cache_dir).glob('BraTS2021_*.json'))


def load_split(path):
    return json.loads(Path(path).read_text())


def case_records(cache_dir, ids):
    folder, out = Path(cache_dir), []
    for key in ids:
        rec = dict(id=key, image=str(folder / f'{key}_image.npy'),
                   label=str(folder / f'{key}_label.npy'), meta=str(folder / f'{key}.json'))
        if not all(Path(rec[k]).exists() for k in ('image', 'label', 'meta')):
            raise FileNotFoundError(f'Incomplete cache entry {key}')
        out.append(rec)
    return out


class LoadCachedd(T.MapTransform):
    """Load npy arrays: image -> float32 (4,Z,Y,X), label -> uint8 (1,Z,Y,X)."""

    def __init__(self):
        super().__init__(keys=('image', 'label'))

    def __call__(self, data):
        d = dict(data)
        d['image'] = torch.from_numpy(np.load(d['image']).astype(np.float32))
        d['label'] = torch.from_numpy(np.load(d['label']))[None]
        d['brain'] = (d['image'] != 0).any(dim=0, keepdim=True).to(torch.uint8)
        return d


class RandChannelDropoutd(T.RandomizableTransform, T.MapTransform):
    """With probability prob, zero one randomly chosen MRI channel (simulates a missing sequence)."""

    def __init__(self, keys='image', prob=0.1):
        T.RandomizableTransform.__init__(self, prob)
        T.MapTransform.__init__(self, keys)
        self.channel = 0

    def randomize(self, data=None):
        super().randomize(None)
        self.channel = int(self.R.randint(4))

    def __call__(self, data):
        d = dict(data)
        self.randomize()
        if self._do_transform:
            for k in self.keys:
                d[k] = d[k].clone()
                d[k][self.channel] = 0
        return d


def _augmentations():
    k = ('image', 'label')
    return [
        T.RandFlipd(k, prob=0.5, spatial_axis=0), T.RandFlipd(k, prob=0.5, spatial_axis=1),
        T.RandFlipd(k, prob=0.5, spatial_axis=2),
        T.RandRotate90d(k, prob=0.5, max_k=3, spatial_axes=(1, 2)),
        T.Rand3DElasticd(k, sigma_range=(5, 7), magnitude_range=(50, 100), prob=0.1,
                         mode=('bilinear', 'nearest'), padding_mode='zeros'),
        T.RandScaleIntensityd('image', factors=0.1, prob=0.5),
        T.RandShiftIntensityd('image', offsets=0.1, prob=0.5),
        T.RandGaussianNoised('image', prob=0.15, std=0.1),
        T.RandGaussianSmoothd('image', sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0), prob=0.1),
        RandChannelDropoutd('image', prob=0.1),
    ]


def build_transforms(cfg, train=True):
    """Training: pad short axes, tumour-biased random crop, augmentation. Eval: whole crop."""
    if not train:
        return T.Compose([LoadCachedd(), T.EnsureTyped(('image', 'label'), track_meta=False)])
    d, k = cfg['data'], ('image', 'label')
    pos = float(d['pos_fraction'])
    steps = [
        LoadCachedd(),
        T.SpatialPadd((*k, 'brain'), spatial_size=d['patch']),
        # image_key='brain' keeps the non-tumour crops centred on brain tissue, not on air.
        T.RandCropByPosNegLabeld(k, label_key='label', image_key='brain', image_threshold=0,
                                 spatial_size=d['patch'], pos=pos, neg=1.0 - pos, num_samples=1),
        T.DeleteItemsd('brain'),
    ]
    if d.get('augment', True):
        steps += _augmentations()
    steps.append(T.EnsureTyped(k, dtype=(torch.float32, torch.uint8), track_meta=False))
    pipeline = T.Compose(steps)
    pipeline.set_random_state(cfg.get('seed', 42))
    return pipeline
