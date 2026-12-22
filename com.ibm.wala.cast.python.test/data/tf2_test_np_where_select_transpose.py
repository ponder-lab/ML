# Test https://github.com/wala/ML/issues/1550: what `np.where` returns when called with `x` and `y` is
# an array, whose methods a program calls.
import numpy as np


def consume(x):
    assert x.shape == (4, 3)
    assert x.dtype == np.float32


a = np.ones([3, 4], dtype=np.float32)
b = np.zeros([3, 4], dtype=np.float32)
consume(np.where(a > 0, a, b).transpose())
