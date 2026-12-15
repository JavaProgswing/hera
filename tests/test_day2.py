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


def test_cache_inventory(tmp_path):
    from scripts.cache_check import check
    key='BraTS2021_99999'
    rows={key:dict(voxels_1=0,voxels_2=0,voxels_4=1)}
    y=np.zeros((3,3,3),dtype='uint8')
    y[0,0,0]=3
    x=np.zeros((4,3,3,3),dtype='float16')
    save(tmp_path,key,x,y,dict(crop_zyx=list(y.shape)))
    receipt=check(tmp_path,rows)
    assert receipt['cases']==1 and receipt['arrays']==2
    assert receipt['bytes_including_metadata']==sum(p.stat().st_size for p in tmp_path.iterdir())
    rows[key]['voxels_4']=2
    with pytest.raises(ValueError):
        check(tmp_path,rows)
    with pytest.raises(ValueError):
        check(tmp_path,{})


def test_padding_preserves_coordinates():
    from src.patches import pad_for_patch
    mask=np.arange(30,dtype=np.uint8).reshape(2,5,3)
    x=np.stack([mask]*4)
    im,y,back=pad_for_patch(x,mask,(5,4,3))
    assert im.shape==(4,5,5,3) and y.shape==(5,5,3)
    np.testing.assert_array_equal(mask,y[back])
    np.testing.assert_array_equal(x,im[(slice(None),)+back])
    assert y.sum()==mask.sum()
