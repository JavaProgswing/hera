"""Read BraTS 2021 training data in place. Never extract archive paths."""
import argparse
import csv
import json
import re
import tarfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import gzip
import nibabel as nib
import numpy as np

MODES = ('flair','t1','t1ce','t2','seg')
LABELS = (0,1,2,4)
CASE = re.compile(r'BraTS2021_\d+')
FIELDS = ['case','files','shape','spacing_mm','orientation',
          *[f'{m}_{s}' for m in MODES[:-1] for s in ('min','max','mean')],
          'labels', *[f'voxels_{v}' for v in LABELS], 'status']


def members(source):
    if source.is_dir():
        for p in sorted(source.rglob('*')):
            if p.is_dir():
                yield PurePosixPath(p.relative_to(source)), None
            elif p.is_file():
                yield PurePosixPath(p.relative_to(source)), p.read_bytes
    else:
        with tarfile.open(source, 'r:*') as archive:
            for item in archive:
                if item.isdir():
                    yield PurePosixPath(item.name), None
                elif item.isfile():
                    yield PurePosixPath(item.name), archive.extractfile(item).read


def measure(mode, blob):
    img = nib.Nifti1Image.from_bytes(gzip.decompress(blob))
    a = np.asanyarray(img.dataobj)
    spacing = tuple(float(x) for x in img.header.get_zooms())
    axes = ''.join(nib.aff2axcodes(img.affine))
    meta = (a.shape, spacing, axes)
    info = {}
    issues = []
    if a.shape != (240,240,155) or not np.allclose(spacing, (1,1,1)):
        issues.append(mode + ':geometry')
    if mode == 'seg':
        counts = [int(np.count_nonzero(a == x)) for x in LABELS]
        known = [str(x) for x,n in zip(LABELS, counts) if n]
        if sum(counts) != a.size:
            issues.append('unexpected labels')
            known = [str(x) for x in np.unique(a)]
        info['labels'] = '|'.join(known)
        info.update({f'voxels_{v}':n for v,n in zip(LABELS, counts)})
    else:
        lo, hi, avg = a.min(), a.max(), a.mean(dtype=np.float64)
        if not np.isfinite([lo,hi,avg]).all() or hi == lo:
            issues.append(mode + ':nonfinite or constant')
        info.update({mode+'_min':float(lo), mode+'_max':float(hi),
                     mode+'_mean':round(float(avg),6)})
    return meta, img.affine, info, issues


def collect(pending, cases):
    key, mode, future = pending.popleft()
    row = cases[key]
    try:
        meta, affine, info, issues = future.result()
        row['issues'].extend(issues)
        if row.setdefault('meta',meta) != meta or not np.allclose(
                row.setdefault('affine',affine), affine, atol=1e-4, rtol=0):
            row['issues'].append(mode+':misaligned')
        shape, spacing, axes = meta
        row['data'].update(shape='x'.join(map(str,shape)),
                           spacing_mm='x'.join(map(str,spacing)), orientation=axes, **info)
    except Exception as error:
        row['issues'].append(f'{mode}:{error}')


def audit(source, workers):
    pending, cases, extras = deque(), {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, read in members(source):
            folder = path if read is None else path.parent
            if not CASE.fullmatch(folder.name):
                if read and path.name != '.DS_Store':
                    extras.append(str(path))
                continue
            name = folder.name
            if name not in cases and len(cases)%50 == 0:
                print(f'{len(cases)} cases encountered', flush=True)
            row = cases.setdefault(name, dict(data=dict(case=name,files=0), issues=[],
                                              modes=set(), folder=folder))
            if folder != row['folder']:
                row['issues'].append('duplicate folder')
            if read is None:
                continue
            row['data']['files'] += 1
            mode = next((m for m in MODES if path.name == f'{name}_{m}.nii.gz'), None)
            if not mode or mode in row['modes']:
                row['issues'].append('extra/duplicate '+path.name)
                continue
            row['modes'].add(mode)
            pending.append((name, mode, pool.submit(measure, mode, read())))
            if len(pending) >= workers*2:
                collect(pending,cases)
        while pending:
            collect(pending,cases)
    rows = []
    for name, row in sorted(cases.items()):
        missing = set(MODES)-row['modes']
        if missing:
            row['issues'].append('missing '+','.join(sorted(missing)))
        rows.append(dict(**row['data'],status=' | '.join(row['issues']) or 'ok'))
    return rows, extras


def main():
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--expected',type=int,default=1251)
    p.add_argument('--out',type=Path,default=Path('results/data_audit.csv'))
    args = p.parse_args()
    start = time.perf_counter()
    rows, extras = audit(args.source,args.workers)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('w',newline='',encoding='utf-8') as fp:
        writer = csv.DictWriter(fp,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = dict(cases=len(rows),files=sum(r['files'] for r in rows),
                  passed=sum(r['status']=='ok' for r in rows), extras=len(extras),
                  seconds=round(time.perf_counter()-start,2))
    print(json.dumps(report))
    return int(bool(extras) or report['passed'] != len(rows) or len(rows)!=args.expected)


if __name__ == '__main__':
    raise SystemExit(main())
