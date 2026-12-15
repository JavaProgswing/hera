"""Render local QA from the training partition only. No model outputs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/figures'
OUT.mkdir(exist_ok=True,parents=True)
COLORS = np.array([[0,0,0,0],[1,.38,.34,.56],[.12,.85,.78,.44],[1,.83,.16,.76]])
LABELS = ['1  NCR','2  ED','4  ET']
NAMES = ['T1','T1ce','T2','FLAIR']

def reloaded(folder,k,r):
    x = np.load(folder/f'{k}_image.npy',mmap_mode='r')
    y = np.load(folder/f'{k}_label.npy',mmap_mode='r')
    meta = json.loads((folder/f'{k}.json').read_text())
    if x.dtype!=np.float16 or y.dtype!=np.uint8 or x.shape!=(4,*y.shape):
        raise ValueError('Unexpected format')
    assert list(y.shape)==meta['crop_zyx']
    assert np.isfinite(x).all() and y.max()<=3
    assert [int(np.count_nonzero(y==i)) for i in (1,2,3)]==[int(r['voxels_'+j]) for j in '124']
    brain = np.any(x!=0,axis=0)
    assert brain.sum()==meta['brain']
    for v in x:
        a = v[brain].astype('float32')
        assert abs(a.mean())<.001 and abs(a.std()-1)<.001
    z = int(np.argmax(np.count_nonzero(y,axis=(1,2))))
    print(k,x.shape,meta['brain'],'reload checks passed')
    return x[:,z].copy(),y[z].copy(),z+meta['origin_zyx'][0]

def panel(keys,rows,title,path,cache=None):
    count = len(keys)
    fig,axes=plt.subplots(count,4,figsize=(10,2.26*count+1.28),squeeze=False)
    fig.patch.set_facecolor('#101922')
    for i,k in enumerate(keys):
        r = rows[k]
        if cache:
            x,y,z = reloaded(cache,k,r)
        else:
            with np.load(ROOT/'results'/f'{k}.npz') as d:
                x,y,z = d['x'],d['y'],int(d['z'])
        # Audited axes LPS. Rotate axial rows/columns to put anterior up and left on left.
        for j,ax in enumerate(axes[i]):
            ax.set_facecolor('black')
            display = np.where(np.any(x!=0,axis=0),x[j],-2.25)
            ax.imshow(display[::-1,::-1],cmap='gray',vmin=-2.25,vmax=3.25,interpolation='nearest')
            ax.imshow(COLORS[y[::-1,::-1]],interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i==0:
                ax.set_title(NAMES[j],color='white',size=11,weight='bold')
            if j==0:
                label = f"{k[-5:]}\nz = {z}\nED {int(r['voxels_2'])/1000:.1f} mL\nET {int(r['voxels_4'])/1000:.3f} mL"
                ax.set_ylabel(label,rotation=0,labelpad=9,va='center',ha='right',color='#d1dde8',size=9)
    height = fig.get_figheight()
    fig.text(.017,1-.27/height,title,color='white',size=13,weight='bold',va='center')
    fig.legend(handles=[Patch(color=COLORS[i+1,:3],label=v) for i,v in enumerate(LABELS)],
               loc='upper right',ncol=3,frameon=False,labelcolor='white',fontsize=9)
    fig.text(.02,.16/height,'Training cases   /   Largest WT slice   /   z is the original zero-based index   /   Volumes cover the whole scan',color='#ced8e5',size=9)
    fig.subplots_adjust(left=.13,right=.995,top=1-.88/height,bottom=.39/height,wspace=.015,hspace=.05)
    fig.savefig(path,dpi=145)
    if count==12:
        fig.savefig(OUT/'qa-overview.png',dpi=65)
    plt.close(fig)

def main():
    with (ROOT/'results/data_audit.csv').open() as f:
        rows = {r['case']:r for r in csv.DictReader(f)}
    keys = json.loads((ROOT/'results/qa.json').read_text())
    train = json.loads((ROOT/'data/split.json').read_text())['train']
    assert len(set(keys))==12 and set(keys)<=set(train)
    panel(keys,rows,'BraTS  /  12 training cases',OUT/'qa-12.png')
    panel(keys[:3],rows,'Cache check  /  Reloaded arrays',OUT/'reload-3.png',ROOT/'data/cache')

if __name__=='__main__':
    main()
