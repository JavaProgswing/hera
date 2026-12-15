import gzip
import tarfile

import nibabel as nib
import numpy as np
import pytest
from scripts.audit_data import MODES, audit, measure

def volume(a):
    image = nib.Nifti1Image(np.array(a, dtype=np.int16).reshape(2,2,2),np.eye(4))
    return gzip.compress(image.to_bytes())

def test_measure():
    meta, _, stats, errors = measure('seg',volume([0,1,1,2,2,4,4,4]))
    assert meta[2] == 'RAS'
    assert errors == ['seg:geometry']
    assert stats['labels']=='0|1|2|4'
    assert [stats['voxels_'+str(i)] for i in (0,1,2,4)] == [1,2,2,3]
    assert 'unexpected labels' in measure('seg',volume(range(8)))[3]
    assert measure('t2',volume(range(8)))[2]=={'t2_min':0,'t2_max':7,'t2_mean':3.5}

@pytest.mark.parametrize('tarred',[True,False])
def test_archive_and_folder(tmp_path,tarred):
    case = 'BraTS2021_00011'
    folder = tmp_path/case
    folder.mkdir()
    for m in MODES:
        if m != 't1':
            (folder/f'{case}_{m}.nii.gz').write_bytes(
                b'broken' if m=='t2' else volume([0,1,2,0,0,0,2,0]))
    source = tmp_path
    if tarred:
        source = tmp_path/'sample.tar'
        with tarfile.open(source,'w') as tf:
            tf.add(folder,arcname=case)
    rows, extras = audit(source,2)
    assert len(rows)==1 and not extras
    assert rows[0]['voxels_4']==0 and rows[0]['labels']=='0|1|2'
    assert 'missing t1' in rows[0]['status']
    assert 't2:' in rows[0]['status'] and rows[0]['files']==4
