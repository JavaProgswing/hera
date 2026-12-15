import numpy as np
import pytest
from scripts.split import split
from scripts.preprocess import transform, save, verify

def test_split():
    rows = [dict(case=str(i),voxels_4=int(i>=33)) for i in range(1251)]
    groups = split(rows)
    assert groups==split(rows[::-1])
    assert [len(groups[k]) for k in ('train','val','test')]==[875,125,251]
    assert [sum(int(x)<33 for x in groups[k]) for k in ('train','val','test')]==[23,3,7]
    assert len(set(sum(groups.values(),[])))==1251

def test_mask_and_reload(tmp_path):
    x = np.zeros((5,6,7),dtype='int16')
    x[1,2,3], x[2,4,5] = 2,4
    y = np.zeros_like(x)
    y[1,2,3] = 4
    im,lab,meta = transform([x]*4,y)
    assert im.shape==(4,2,3,3) and lab[0,0,0]==3
    assert im[0,0,0,0]==-1 and im[0,1,2,2]==1 and np.count_nonzero(im)==8
    save(tmp_path,'example',im,lab,meta)
    verify(tmp_path,'example',im,lab,meta)
    with pytest.raises(ValueError):
        transform([y]*4,x)
    with pytest.raises(ValueError):
        transform([np.zeros_like(x)]*4,y)
