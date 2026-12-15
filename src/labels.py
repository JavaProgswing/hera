"""BraTS 2021 labels. Public inputs are disk masks unless documented."""
import numpy as np

def _map(mask, source, target):
    mask = np.asarray(mask)
    if not np.isin(mask, [0,1,2,source]).all():
        raise ValueError(f'Expected only 0, 1, 2, {source}')
    out = mask.astype(np.uint8, copy=True)
    out[out == source] = target
    return out

def to_train(raw):
    return _map(raw, 4, 3)

def to_disk(internal):
    return _map(internal, 3, 4)

def regions(raw):
    """Return boolean whole tumour, core and enhancing masks in that order."""
    m = to_train(raw)
    return m != 0, (m == 1) | (m == 3), m == 3
