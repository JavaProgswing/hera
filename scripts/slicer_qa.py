"""Run in a fresh Slicer process with --no-main-window --python-script."""
import csv
import json
import traceback
from pathlib import Path
import numpy as np
import slicer
import vtk

root = Path(__file__).resolve().parents[1]
def check(key, row):
    nodes = {}
    matrices = []
    for mod in ['t1','t1ce','t2','flair','seg']:
        path = root/'data'/'inspection'/key/f'{key}_{mod}.nii.gz'
        loader = slicer.util.loadLabelVolume if mod == 'seg' else slicer.util.loadVolume
        node = nodes[mod] = loader(str(path))
        assert node.GetImageData().GetDimensions() == (240,240,155)
        matrix = vtk.vtkMatrix4x4()
        node.GetIJKToRASMatrix(matrix)
        matrices.append([[matrix.GetElement(i,j) for i in range(4)] for j in range(4)])
    assert np.allclose(matrices,matrices[0],atol=1e-4)
    slicer.util.setSliceViewerLayers(background=nodes['t1ce'],label=nodes['seg'],labelOpacity=.45)
    slicer.app.processEvents()
    mask = slicer.util.arrayFromVolume(nodes['seg'])
    counts = {str(int(v)):int(n) for v,n in zip(*np.unique(mask,return_counts=True))}
    assert counts == {v:int(row['voxels_'+v]) for v in '0124' if int(row['voxels_'+v])}
    for node in nodes.values():
        slicer.mrmlScene.RemoveNode(node)
    return counts

try:
    with (root/'results/data_audit.csv').open() as f:
        rows = {r['case']:r for r in csv.DictReader(f)}
    output = {key:check(key,rows[key]) for key in ('BraTS2021_00000','BraTS2021_00002','BraTS2021_01433')}
    (root/'results/slicer.json').write_text(json.dumps(output,indent=2))
    slicer.util.exit(0)
except Exception:
    (root/'logs/slicer-error.log').write_text(traceback.format_exc())
    slicer.util.exit(1)
