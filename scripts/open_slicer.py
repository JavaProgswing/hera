"""Run inside 3D Slicer with --python-script. Load exported NIfTI files locally."""
import os
from pathlib import Path
import slicer

root = Path(__file__).resolve().parents[1] / 'data' / 'inspection'
case = os.environ.get('HERA_CASE','BraTS2021_00000')
if case not in ('BraTS2021_00000','BraTS2021_00002','BraTS2021_01433'):
    raise ValueError('Choose one of the three exported cases')

def load(mode):
    path = root / case / f'{case}_{mode}.nii.gz'
    if not path.is_file():
        raise FileNotFoundError(path)
    if mode == 'seg':
        return slicer.util.loadLabelVolume(str(path))
    return slicer.util.loadVolume(str(path))

images = {m:load(m) for m in ('t1','t1ce','t2','flair','seg')}
slicer.util.setSliceViewerLayers(background=images['t1ce'], label=images['seg'], labelOpacity=0.45)
slicer.util.resetSliceViews()
print('Loaded', case, 'Switch the background volume to compare the sequences.')
