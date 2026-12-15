"""Check all saved pairs against the audit and emit an aggregate receipt."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def check(folder,rows):
    ids = set(rows)
    for suffix in ('_image.npy','_label.npy','.json'):
        names = {p.name.removesuffix(suffix) for p in folder.glob('BraTS2021_*'+suffix)}
        if names!=ids:
            raise ValueError(f'{suffix} missing {len(ids-names)}, extra {len(names-ids)}')
    total = 0
    for k,r in rows.items():
        m = folder/(k+'.json')
        meta = json.loads(m.read_text())
        total += m.stat().st_size
        shape = tuple(meta['crop_zyx'])
        for suffix,dt,expected in [('_image.npy',np.float16,(4,*shape)),('_label.npy',np.uint8,shape)]:
            p = folder/(k+suffix)
            total += p.stat().st_size
            a = np.load(p,mmap_mode='r',allow_pickle=False)
            if a.dtype!=dt or a.shape!=expected:
                raise ValueError('Unexpected array format '+k)
            if dt==np.uint8:
                if a.max()>3 or list(np.bincount(a.ravel(),minlength=4)[1:])!=[int(r['voxels_'+v]) for v in '124']:
                    raise ValueError('Label discrepancy '+k)
            del a
    return dict(cases=len(rows),arrays=2*len(rows),bytes_including_metadata=total,GiB=round(total/2**30,4))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args = p.parse_args()
    with open('results/data_audit.csv') as f:
        rows = {r['case']:r for r in csv.DictReader(f)}
    if len(rows)!=1251:
        raise ValueError('Incomplete CSV')
    result = check(args.folder,rows)
    print(json.dumps(result,indent=2))
    Path('reports/cache-receipt.json').write_text(json.dumps(result,indent=2))
