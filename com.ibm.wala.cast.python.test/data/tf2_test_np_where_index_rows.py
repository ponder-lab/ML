# Test https://github.com/wala/ML/issues/1550: an array indexed by the index array `np.where` returns
# keeps its leading axis, as it does for any index array, rather than losing it as for an integer.
import numpy as np


def consume(x):
    assert x.shape == (2, 50)
    assert x.dtype == np.float32


feats = np.ones([4, 50]).astype(np.float32)
ids = np.array([1, 2, 1, 2])
mask_indices = np.where(ids == 1)[0]
consume(feats[mask_indices])
