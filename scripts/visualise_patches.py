"""Draw 6 augmented training patches (FLAIR + T1ce, label overlay) to reports/figures/aug-patches.png.

    python scripts/visualise_patches.py --config configs/base.yaml
The figure stays local (reports/figures is git-ignored).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import available
from src.config import load_config
from src.datasets import build_transforms, case_records

COLOURS = ListedColormap([(0, 0, 0, 0), (1, 0.2, 0.2, 0.6), (0.2, 1, 0.2, 0.45), (1, 1, 0, 0.7)])


def middle_tumour_slice(label):
    area = (label > 0).sum(axis=(1, 2))
    return int(area.argmax()) if area.any() else label.shape[0] // 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/base.yaml')
    p.add_argument('--out', default='reports/figures/aug-patches.png')
    a = p.parse_args()
    cfg = load_config(a.config)
    recs = case_records(cfg['cache_dir'], available(cfg, 'train')[:3])
    t = build_transforms(cfg, train=True)
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.5))
    for i in range(6):
        out = t(dict(recs[i % len(recs)]))
        out = out[0] if isinstance(out, list) else out
        x, y = out['image'].numpy(), out['label'][0].numpy()
        z = middle_tumour_slice(y)
        for row, (ch, name) in enumerate([(3, 'FLAIR'), (1, 'T1ce')]):
            ax = axes[row, i]
            ax.imshow(x[ch, z], cmap='gray', vmin=-2, vmax=4)
            ax.imshow(y[z], cmap=COLOURS, vmin=0, vmax=3, interpolation='nearest')
            ax.set_title(f'patch {i + 1} · {name} · z={z}', fontsize=9)
            ax.axis('off')
    fig.suptitle('Augmented 128³ patches · red NCR · green ED · yellow ET', fontsize=12)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print('Saved', a.out, 'labels in patches:', np.unique(y).tolist())


if __name__ == '__main__':
    main()
