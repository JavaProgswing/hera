"""Prepare BraTS in Z,Y,X order. Defaults to measuring all crops without writing a full cache."""
import argparse
import csv
import gzip
import json
import os
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import nibabel as nib
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.labels import to_train

CHANNELS = ('t1','t1ce','t2','flair')
MODES = CHANNELS+('seg',)
ROOT = Path(__file__).resolve().parents[1]

def bbox(mask):
    if not mask.any():
        raise ValueError('Empty brain mask')
    bounds = []
    for axes in ((1,2),(0,2),(0,1)):
        indices = np.flatnonzero(mask.any(axis=axes))
        bounds.append(slice(int(indices[0]),int(indices[-1])+1))
    return tuple(bounds)

def transform(images, label):
    if len(images)!=4 or any(a.shape!=label.shape for a in images):
        raise ValueError('Image and mask shapes disagree')
    mask = np.zeros(label.shape,dtype=bool)
    for a in images:
        mask |= a!=0
    cut = bbox(mask)
    brain = mask[cut]
    if np.count_nonzero(label)!=np.count_nonzero(label[cut]):
        raise ValueError('Crop would remove labelled voxels')
    y = to_train(label[cut])
    x = np.zeros((4,)+brain.shape,dtype=np.float16)
    stats = []
    for i,a in enumerate(images):
        values = a[cut][brain].astype(np.float32)
        mu,sd = float(values.mean(dtype=np.float64)),float(values.std(dtype=np.float64))
        if not np.isfinite(mu+sd) or sd<=0:
            raise ValueError('Invalid channel statistics')
        x[i][brain] = (values-mu)/sd
        stats.append([mu,sd])
    meta = dict(shape_zyx=list(label.shape),origin_zyx=[s.start for s in cut],
                crop_zyx=list(y.shape),channels=list(CHANNELS),stats=stats,
                brain=int(brain.sum()), tumour_in_brain=int(np.count_nonzero(y[brain])))
    return x,y,meta

def save(folder,key,x,y,meta):
    folder.mkdir(exist_ok=True,parents=True)
    for suffix,a in [('image',x),('label',y)]:
        path = folder/f'{key}_{suffix}.npy'
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.save(f,a,allow_pickle=False)
        os.replace(temp,path)
    path = folder/f'{key}.json'
    path.with_suffix('.tmp').write_text(json.dumps(meta))
    os.replace(path.with_suffix('.tmp'),path)

def verify(folder,key,x,y,meta):
    for suffix,expected,dtype in [('image',x,np.float16),('label',y,np.uint8)]:
        a = np.load(folder/f'{key}_{suffix}.npy',mmap_mode='r',allow_pickle=False)
        if a.dtype!=dtype or not np.array_equal(a,expected):
            raise ValueError(f'{key} reload failed for {suffix}')
    if json.loads((folder/f'{key}.json').read_text())!=meta:
        raise ValueError('Geometry reload failed')

def unpack(blobs):
    arrays = []
    affine = None
    for m in MODES:
        img = nib.Nifti1Image.from_bytes(gzip.decompress(blobs[m]))
        if affine is None:
            affine = img.affine
        if not np.allclose(img.affine,affine,rtol=0,atol=1e-4):
            raise ValueError('Grid mismatch')
        arrays.append(np.asanyarray(img.dataobj).transpose(2,1,0).copy())
    return arrays,affine.tolist()

def batches(source,keys):
    pending = {}
    with tarfile.open(source,'r:') as ar:
        for item in ar:
            if not item.isfile():
                continue
            path = Path(item.name)
            k = path.parent.name
            if k not in keys:
                continue
            m = next((m for m in MODES if path.name==f'{k}_{m}.nii.gz'),None)
            if m is None:
                raise ValueError(item.name)
            blobs = pending.setdefault(k,{})
            if m in blobs:
                raise ValueError('Duplicate modality')
            blobs[m] = ar.extractfile(item).read()
            if len(blobs)==5:
                yield k,pending.pop(k)
            if len(pending)>12:
                raise ValueError('Expected the archive grouped by case')

def one(k,blobs,row,cache,qa,samples):
    arrays,affine = unpack(blobs)
    x,y,meta = transform(arrays[:4],arrays[4])
    meta['affine_xyz'] = affine
    counts = np.bincount(y.ravel(),minlength=4)
    if list(counts[1:])!=[int(row['voxels_'+v]) for v in '124']:
        raise ValueError('Mask counts differ from audit '+k)
    if k in qa:
        z = int(np.argmax(np.count_nonzero(y,axis=(1,2))))
        np.savez(ROOT/'results'/f'{k}.npz',x=x[:,z],y=y[z],z=z+meta['origin_zyx'][0])
    if cache or k in samples:
        folder = cache or ROOT/'data/cache'
        save(folder,k,x,y,meta)
        verify(folder,k,x,y,meta)
    return dict(case=k,brain=meta['brain'],tumour_in_brain=meta['tumour_in_brain'],
                image_label_bytes=x.nbytes+y.nbytes+256,shape='x'.join(map(str,y.shape)))

def run(args,rows,qa):
    waiting = deque()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k,b in batches(args.archive,rows):
            waiting.append(pool.submit(one,k,b,rows[k],args.cache,qa,qa[:3]))
            if len(waiting)>=args.workers+1:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--cache',type=Path,help='Save all pairs to a dedicated directory')
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    start = time.perf_counter()
    with (ROOT/'results/data_audit.csv').open() as f:
        rows = {r['case']:r for r in csv.DictReader(f)}
    split = json.loads((ROOT/'data/split.json').read_text())
    if len(rows)!=1251 or set(rows)!=set(sum(split.values(),[])):
        raise ValueError('Audit and split do not match')
    qa = random.Random(42).sample(sorted(split['train']),12)
    (ROOT/'results/qa.json').write_text(json.dumps(qa))
    if args.cache:
        args.cache.mkdir(exist_ok=True,parents=True)
        if any(args.cache.iterdir()):
            raise ValueError('Choose an empty cache folder to protect existing files')
        if shutil.disk_usage(args.cache).free<105*2**30:
            raise OSError('Need 105 GiB free for worst-case full-grid arrays and reserve')
    results = []
    with (ROOT/'results/crops.csv').open('w',newline='') as f:
        for out in run(args,rows,qa):
            if not results:
                writer = csv.DictWriter(f,fieldnames=list(out))
                writer.writeheader()
            writer.writerow(out)
            results.append(out)
            if len(results)%25==0:
                f.flush()
                print(len(results),round(time.perf_counter()-start),flush=True)
    if len(results)!=1251 or {r['case'] for r in results}!=set(rows):
        raise ValueError('Incomplete archive')
    print({k:sum(r[k] for r in results) for k in ['brain','tumour_in_brain','image_label_bytes']})
    folder = args.cache or ROOT/'data/cache'
    print('Files',len(list(folder.glob('*.npy'))),'bytes',sum(p.stat().st_size for p in folder.glob('*.npy')))
    print('Done',len(results),round(time.perf_counter()-start,2))

if __name__=='__main__':
    main()
