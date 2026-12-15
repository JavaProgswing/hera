"""Train one run from a YAML config: AMP, grad-clip, cosine LR, best+last checkpoints, resume,
TensorBoard, per-epoch sliding-window Dice on fixed validation cases, early stopping.

    python scripts/train.py --config configs/r0.yaml [--resume] [--max-steps N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from monai.data import DataLoader, Dataset, list_data_collate

# TensorBoard imports TensorFlow when it is installed. A TensorFlow build that disagrees with the
# installed protobuf crashes that import, so hide it: TensorBoard then uses its own TF-free writer.
sys.modules.setdefault('tensorflow', None)
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.datasets import build_transforms, cached_ids, case_records, load_split
from src.engine import build_loss, build_model, evaluate, mean_dice, seed_everything, train_step


def available(cfg, part):
    """Split ids of one partition that are present in the cache, in split order."""
    ids = load_split(cfg['split'])[part]
    have = set(cached_ids(cfg['cache_dir']))
    missing = [k for k in ids if k not in have]
    if missing:
        print(f'WARNING {len(missing)} {part} cases missing from cache', flush=True)
    return [k for k in ids if k in have]


def make_loader(cfg, ids):
    ds = Dataset(case_records(cfg['cache_dir'], ids), build_transforms(cfg, train=True))
    w = cfg['data']['workers']
    return DataLoader(ds, batch_size=cfg['train']['batch_size'], shuffle=True, num_workers=w,
                      collate_fn=list_data_collate, pin_memory=True, persistent_workers=w > 0)


def setup(cfg, steps_total, device):
    model = build_model(cfg).to(device)
    o = cfg['optim']
    opt = torch.optim.AdamW(model.parameters(), lr=o['lr'], weight_decay=o['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total, eta_min=o['min_lr'])
    scaler = torch.amp.GradScaler(device.type, enabled=cfg['train']['amp'])
    return model, opt, sched, scaler


def save(path, model, opt, sched, scaler, state):
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict(), state=state), path)


def run(cfg, train_ids, val_ids, resume=False):
    seed_everything(cfg['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(cfg['out_dir'])
    out.mkdir(parents=True, exist_ok=True)
    t = cfg['train']
    loader = make_loader(cfg, train_ids)
    per_epoch = t.get('steps_per_epoch') or len(loader)
    total = t.get('max_steps') or per_epoch * t['epochs']
    model, opt, sched, scaler = setup(cfg, total, device)
    state = dict(step=0, epoch=0, best=-1.0, best_epoch=-1)
    if resume and (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location=device)
        for obj, key in [(model, 'model'), (opt, 'opt'), (sched, 'sched'), (scaler, 'scaler')]:
            obj.load_state_dict(ck[key])
        state = ck['state']
        print(f'Resumed at step {state["step"]}', flush=True)
    writer, loss_fn, val = SummaryWriter(out / 'tb'), build_loss(), case_records(cfg['cache_dir'], val_ids)
    torch.cuda.reset_peak_memory_stats() if device.type == 'cuda' else None
    start = time.time()
    while state['step'] < total:
        state = run_epoch(cfg, model, loader, loss_fn, opt, sched, scaler, device, writer, state, per_epoch, total)
        rows = evaluate(model, val, cfg, device)
        score = mean_dice(rows)
        writer.add_scalar('val/mean_dice', score, state['epoch'])
        if score > state['best']:
            state.update(best=score, best_epoch=state['epoch'])
            save(out / 'best.pt', model, opt, sched, scaler, state)
        save(out / 'last.pt', model, opt, sched, scaler, state)
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else 0
        print(f'epoch {state["epoch"]} val_mean_dice {score:.4f} best {state["best"]:.4f} '
              f'peak_mem_MiB {mem:.0f} hours {(time.time() - start) / 3600:.3f}', flush=True)
        if t.get('patience') and state['epoch'] - state['best_epoch'] >= t['patience']:
            print('Early stopping', flush=True)
            break
    (out / 'summary.json').write_text(json.dumps(dict(state, gpu_hours=(time.time() - start) / 3600), indent=2))
    writer.close()
    return model, state, rows


def run_epoch(cfg, model, loader, loss_fn, opt, sched, scaler, device, writer, state, per_epoch, total):
    model.train()
    done = 0
    while done < per_epoch and state['step'] < total:
        for batch in loader:
            loss = train_step(model, batch, loss_fn, opt, scaler, cfg, device)
            sched.step()
            state['step'] += 1
            done += 1
            writer.add_scalar('train/loss', loss, state['step'])
            if state['step'] % cfg['train']['log_every'] == 0:
                print(f'step {state["step"]}/{total} loss {loss:.4f} lr {sched.get_last_lr()[0]:.2e}', flush=True)
            if done >= per_epoch or state['step'] >= total:
                break
    state['epoch'] += 1
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-steps', type=int)
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.max_steps:
        cfg['train']['max_steps'] = a.max_steps
    val_ids = available(cfg, 'val')[:cfg['eval']['val_cases']]
    run(cfg, available(cfg, 'train'), val_ids, resume=a.resume)


if __name__ == '__main__':
    main()
