"""Smoke test: overfit a few cached training cases and require high Dice on the same cases.

    python scripts/overfit.py --config configs/smoke.yaml
Exits with code 1 if mean Dice over WT/TC/ET is below eval.threshold.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import available, run
from src.config import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/smoke.yaml')
    a = p.parse_args()
    cfg = load_config(a.config)
    ids = available(cfg, 'train')[:cfg['eval']['val_cases']]
    print('Overfitting on', len(ids), 'training cases', flush=True)
    cfg['train']['steps_per_epoch'] = cfg['train']['max_steps']      # one epoch, then evaluate
    _, state, rows = run(cfg, ids, ids)
    for r in rows:
        print({k: round(v, 4) if isinstance(v, float) else '<case>' for k, v in r.items()})
    score = state['best']
    Path(cfg['out_dir'], 'overfit.json').write_text(json.dumps(dict(mean_dice=score, cases=len(rows),
        per_region={k: sum(r[k] for r in rows) / len(rows) for k in rows[0] if k.endswith('_dice')}), indent=2))
    ok = score >= cfg['eval']['threshold']
    print(f'mean Dice {score:.4f} -> {"PASS" if ok else "FAIL"} (threshold {cfg["eval"]["threshold"]})', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
