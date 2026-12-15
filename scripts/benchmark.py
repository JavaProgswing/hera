"""Measure seconds per step and peak GPU memory of R0 for several patch and batch sizes.

    python scripts/benchmark.py            -> reports/benchmark_r0.csv
Uses random input, so it measures the GPU only and not data loading.
"""
import csv
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses import dice_ce_loss
from src.models.resunet3d import ResUNet3D, count_parameters

FULL, HALF = ((32, 64, 128, 256), 320), ((16, 32, 64, 128), 160)


def measure(widths, bottleneck, patch, batch, steps=12, warmup=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net = ResUNet3D(widths=widths, bottleneck=bottleneck).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    x = torch.randn(batch, 4, patch, patch, patch, device='cuda')
    y = torch.randint(0, 4, (batch, 1, patch, patch, patch), device='cuda')
    for i in range(steps):
        if i == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):
            loss = dice_ce_loss(net(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / (steps - warmup), torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    rows = []
    for name, (widths, bottleneck) in dict(full=FULL, half=HALF).items():
        params = count_parameters(ResUNet3D(widths=widths, bottleneck=bottleneck)) / 1e6
        for patch, batch in [(64, 2), (96, 1), (96, 2), (128, 1), (128, 2)]:
            row = dict(widths=name, params_M=round(params, 2), patch=patch, batch=batch)
            try:
                sec, mem = measure(widths, bottleneck, patch, batch)
                # One epoch = 875 patches, the reading of "epoch" used in configs/base.yaml.
                row.update(sec_per_step=round(sec, 3), peak_MiB=round(mem), hours_50_epochs=round(sec * 875 / batch * 50 / 3600, 1), status='ok')
            except torch.OutOfMemoryError:
                row.update(sec_per_step='', peak_MiB='', hours_50_epochs='', status='out of memory')
            print(row, flush=True)
            rows.append(row)
    with open('reports/benchmark_r0.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
