# Test https://github.com/wala/ML/issues/1550: called with `x` and `y`, `np.where` selects per
# element and returns an array of their broadcast shape, not a tuple of index arrays.
import numpy as np


def consume(x):
    assert x.shape == (3, 4)
    assert x.dtype == np.float32


a = np.ones([3, 4], dtype=np.float32)
b = np.zeros([3, 4], dtype=np.float32)
consume(np.where(a > 0, a, b))
