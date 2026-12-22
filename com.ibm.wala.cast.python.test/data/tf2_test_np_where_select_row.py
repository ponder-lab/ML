# Test https://github.com/wala/ML/issues/1550: a subscript of what `np.where` returns when called with
# `x` and `y` is a row of the selected array, not an index array.
import numpy as np


def consume(x):
    assert x.shape == (4,)
    assert x.dtype == np.float32


a = np.ones([3, 4], dtype=np.float32)
b = np.zeros([3, 4], dtype=np.float32)
consume(np.where(a > 0, a, b)[0])
