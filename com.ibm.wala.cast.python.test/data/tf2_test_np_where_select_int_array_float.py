# Test https://github.com/wala/ML/issues/1552: in `np.where`'s selecting form, an integer array
# beside a Python float selects into `float64`, the float's kind.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == np.float64


a = np.array([0.2, 0.7, 0.9], dtype=np.float32)
b = np.array([1, 2, 3], dtype=np.int32)
consume(np.where(a > 0.5, b, 0.5))
