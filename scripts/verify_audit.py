"""Validate the complete training audit and print a case-free report."""
from collections import Counter
from pathlib import Path
import csv
import json
import math

def verify(path):
    with path.open(encoding='utf8',newline='') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows)==len(set(r['case'] for r in rows))==1251
    for row in rows:
        assert row['files']=='5' and row['status']=='ok'
        assert row['shape']=='240x240x155' and row['spacing_mm']=='1.0x1.0x1.0'
        counts = {k:int(row['voxels_'+k]) for k in '0124'}
        assert sum(counts.values()) == 240*240*155
        assert row['labels']=='|'.join(k for k,n in counts.items() if n)
        for m in ('flair','t1','t1ce','t2'):
            low,avg,high = [float(row[f'{m}_{n}']) for n in ('min','mean','max')]
            assert math.isfinite(low) and math.isfinite(high) and low<=avg<=high
    return dict(cases=len(rows),files=len(rows)*5,
                orientations=Counter(r['orientation'] for r in rows),
                label_sets=Counter(r['labels'] for r in rows),
                et_absent=sum(int(r['voxels_4'])==0 for r in rows))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to enable validation')
    print(json.dumps(verify(Path('results/data_audit.csv')),indent=2))
