"""One-time split. Refuses to replace a frozen manifest."""
import csv
import json
import random
import stat
from pathlib import Path

def split(rows):
    ids = sorted((r['case'],int(r['voxels_4'])>0) for r in rows)
    if len(ids)!=1251 or len(set(k for k,_ in ids))!=1251:
        raise ValueError('Expected 1251 distinct subjects')
    rng = random.Random(42)
    out = {k:[] for k in ('train','val','test')}
    absent = sum(not v for _,v in ids)
    for status in (False,True):
        items = [k for k,v in ids if v==status]
        rng.shuffle(items)
        for key,size in zip(out,(875,125,251)):
            n = round(absent*size/1251)
            count = (size-n if status else n) if key!='test' else len(items)
            out[key].extend(items[:count])
            del items[:count]
    for items in out.values():
        rng.shuffle(items)
    return out

if __name__=='__main__':
    with open('results/data_audit.csv') as f:
        rows = list(csv.DictReader(f))
    if any(r['status']!='ok' for r in rows):
        raise ValueError('Check audit first')
    result = split(rows)
    target = Path('data/split.json')
    with target.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    target.chmod(stat.S_IREAD)
    print({k:len(v) for k,v in result.items()})
