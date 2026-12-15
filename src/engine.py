"""Model, loss, one optimisation step and validation, shared by train.py and overfit.py."""
import random

import numpy as np
import torch
from monai.networks.nets import SegResNet

from src.datasets import build_transforms
from src.infer import sliding_window
from src.losses import dice_ce_loss
from src.metrics import case_metrics, dice, region_masks
from src.models.resunet3d import ResUNet3D


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg):
    m = cfg['model']
    if m['name'] == 'segresnet':
        return SegResNet(spatial_dims=3, in_channels=4, out_channels=m['out_channels'],
                         init_filters=m['init_filters'], dropout_prob=m.get('dropout') or None)
    if m['name'] == 'resunet3d':
        return ResUNet3D(out_channels=m['out_channels'], widths=m['widths'],
                         bottleneck=m['bottleneck'], dropout=m.get('dropout') or 0.0)
    raise ValueError(f'Unknown model {m["name"]}')


def build_loss():
    """R0 loss: soft Dice over the 3 foreground classes + cross-entropy over all 4."""
    return dice_ce_loss


def train_step(model, batch, loss_fn, opt, scaler, cfg, device):
    x = batch['image'].to(device, non_blocking=True)
    y = batch['label'].to(device, non_blocking=True).float()
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=cfg['train']['amp']):
        loss = loss_fn(model(x), y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optim']['grad_clip'])
    scaler.step(opt)
    scaler.update()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, records, cfg, device, full=False):
    """Sliding-window prediction on whole cropped volumes. Returns one metrics dict per case."""
    model.eval()
    load, e, rows = build_transforms(cfg, train=False), cfg['eval'], []
    for rec in records:
        d = load(rec)
        logits = sliding_window(model, d['image'][None].to(device), roi=e['roi'],
                                overlap=e['overlap'], amp=cfg['train']['amp'])
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        gt = d['label'][0].numpy()
        if full:
            row = case_metrics(pred, gt)
        else:
            p, g = region_masks(pred), region_masks(gt)
            row = {f'{r}_dice': dice(p[r], g[r]) for r in ('WT', 'TC', 'ET', 'NCR')}
        rows.append(dict(id=rec['id'], **row))
    model.train()
    return rows


def mean_dice(rows):
    """Primary endpoint: mean Dice over ET, TC and WT, averaged across cases."""
    return float(np.mean([(r['WT_dice'] + r['TC_dice'] + r['ET_dice']) / 3 for r in rows]))
