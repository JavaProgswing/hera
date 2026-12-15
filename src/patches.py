"""Geometry helpers for cropped training arrays."""
import numpy as np

def pad_for_patch(image,label,patch_shape):
    """Zero-pad short axes at load time. Return slices that undo the padding."""
    if label.ndim!=3 or image.shape!=(4,*label.shape) or len(patch_shape)!=3:
        raise ValueError('Expected (4,Z,Y,X), (Z,Y,X) and a 3D patch size')
    widths = []
    restore = []
    for n,target in zip(label.shape,patch_shape):
        if target<=0:
            raise ValueError('Patch dimensions must be positive')
        extra = max(0,target-n)
        left = extra//2
        widths.append((left,extra-left))
        restore.append(slice(left,left+n))
    if any(a+b for a,b in widths):
        image = np.pad(image,[(0,0),*widths])
        label = np.pad(label,widths)
    return image,label,tuple(restore)
