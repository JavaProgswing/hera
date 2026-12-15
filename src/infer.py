"""Full-volume sliding-window inference and paste-back to the original BraTS grid."""
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from src.labels import to_disk


@torch.no_grad()
def sliding_window(model, image, roi=(128, 128, 128), overlap=0.5, sw_batch_size=1, amp=False):
    """image (B,4,Z,Y,X) -> logits (B,C,Z,Y,X). Gaussian-weighted blending of overlapping windows.

    MONAI pads volumes smaller than the ROI and crops the output back, so any crop size works.
    """
    with torch.autocast(device_type=image.device.type, enabled=amp):
        out = sliding_window_inference(image, roi, sw_batch_size, model, overlap=overlap,
                                       mode='gaussian', padding_mode='constant', cval=0.0)
    return out.float()


def paste_back(cropped, meta):
    """Insert a cropped internal label map (Z,Y,X) at origin_zyx inside a zero full grid."""
    full = np.zeros(meta['shape_zyx'], dtype=np.uint8)
    origin, size = meta['origin_zyx'], np.asarray(cropped).shape
    if list(size) != list(meta['crop_zyx']):
        raise ValueError(f'Crop shape {size} disagrees with metadata {meta["crop_zyx"]}')
    full[tuple(slice(o, o + s) for o, s in zip(origin, size))] = cropped
    return full


def to_disk_xyz(full_zyx):
    """Internal labels in Z,Y,X -> raw BraTS codes (ET=4) in the NIfTI X,Y,Z order."""
    return to_disk(full_zyx).transpose(2, 1, 0)


def save_nifti(full_zyx, meta, path):
    import nibabel as nib
    nib.save(nib.Nifti1Image(to_disk_xyz(full_zyx), np.asarray(meta['affine_xyz'])), str(path))
