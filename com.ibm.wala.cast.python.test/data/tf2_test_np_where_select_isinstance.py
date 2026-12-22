# Test https://github.com/wala/ML/issues/1550: what `np.where` returns when called with `x` and `y` is
# an array, so a test of whether it is one holds.
import numpy as np


def consume(x):
    assert x.shape == (3, 4)
    assert x.dtype == np.float32


a = np.ones([3, 4], dtype=np.float32)
b = np.zeros([3, 4], dtype=np.float32)
r = np.where(a > 0, a, b)
if isinstance(r, np.ndarray):
    consume(r)
