"""Make an offline axial viewer. Optional --export copies three cases for Slicer."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import tarfile
import zlib
import nibabel as nib
import numpy as np

CASES = ('BraTS2021_00000','BraTS2021_00002','BraTS2021_01433')
MODES = ('t1','t1ce','t2','flair','seg')

def encode(img, mode):
    a = np.asanyarray(nib.as_closest_canonical(img).dataobj)
    if a.shape != (240,240,155):
        raise ValueError('Expected a standard BraTS training volume')
    if mode == 'seg':
        if not np.isin(a,[0,1,2,4]).all():
            raise ValueError('Unknown mask value')
        volume = a.astype('uint8')
    else:
        high = np.percentile(a[a>0],99.5)
        volume = np.clip(a.astype('float32')*(255/high),0,255).astype('uint8')
    stack = volume.transpose(2,1,0)[:,::-1,:]
    return base64.b64encode(zlib.compress(stack.tobytes(),1)).decode('ascii')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('--export',action='store_true')
    args = p.parse_args()
    dest = Path('results')
    dest.mkdir(exist_ok=True)
    records = {}
    with tarfile.open(args.archive,'r:') as tar:
        for key in CASES:
            record = {}
            for mode in MODES:
                name = f'{key}_{mode}.nii.gz'
                item = tar.getmember(f'./{key}/{name}')
                if not item.isfile():
                    raise ValueError(name)
                blob = tar.extractfile(item).read()
                img = nib.Nifti1Image.from_bytes(gzip.decompress(blob))
                if args.export:
                    folder = Path('data/inspection')/key
                    folder.mkdir(parents=True,exist_ok=True)
                    target = folder/name
                    if not target.exists():
                        target.write_bytes(blob)
                    elif target.read_bytes()!=blob:
                        raise ValueError(f'File differs: {target}')
                if mode == 'seg':
                    a = np.asanyarray(img.dataobj)
                    record['start'] = int(np.argmax(np.count_nonzero(a,axis=(0,1))))
                    record['counts'] = [int(np.count_nonzero(a==n)) for n in (1,2,4)]
                record[mode] = encode(img,mode)
            print(key,record['start'],record['counts'])
            records[key] = record
    template = Path(__file__).with_name('review.template').read_text(encoding='utf-8')
    (dest/'review.html').write_text(template.replace('__DATA__',json.dumps(records)),encoding='utf-8')

if __name__ == '__main__':
    main()
