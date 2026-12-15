"""One layer only. Measures training steps without an optimiser or disk I/O."""
import csv
from datetime import datetime
from pathlib import Path
import time
import statistics
import torch

def main():
    print(torch.__version__, torch.version.cuda, 'CUDA available', torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. No CPU fallback for this benchmark.")
    torch.manual_seed(42)
    conv = torch.nn.Conv3d(4, 8, 3, padding=1, device='cuda')
    x = torch.randn((2,4,128,128,128), device='cuda', requires_grad=True)
    def step():
        conv.zero_grad(set_to_none=True)
        x.grad = None
        with torch.autocast('cuda',dtype=torch.float16):
            y = conv(x)
            loss = y.square().mean(dtype=torch.float32)
        loss.backward()
        return loss.detach()
    start = time.perf_counter()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(15):
        tick = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter()-tick)
    elapsed = time.perf_counter()-start
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not all(torch.isfinite(t).all().item() for t in (loss, x.grad, conv.weight.grad)):
        raise RuntimeError("Nonfinite loss or gradient")
    record = dict(date=datetime.now().date(), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  shape='2x4x128x128x128',out_channels=8,kernel=3,amp='fp16',
                  warmup=3, iterations=len(durations), mean_sec=round(statistics.mean(durations),6),
                  median_sec=round(statistics.median(durations),6),
                  peak_allocated_MiB=round(allocated/2**20,2),
                  peak_reserved_MiB=round(reserved/2**20,2),loop_sec=round(elapsed,4),
                  gpu_hours=round(elapsed/3600,8))
    print(record)
    file = Path('reports/gpu_log.csv')
    file.parent.mkdir(exist_ok=True)
    with file.open('a',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=record.keys())
        if stream.tell()==0:
            writer.writeheader()
        writer.writerow(record)

if __name__ == '__main__':
    main()
