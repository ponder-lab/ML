# Test https://github.com/wala/ML/issues/1552: in `np.where`'s selecting form, Python ints select
# into `int64`, as NumPy converts them, not `int32`.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == np.int64


a = np.array([0.2, 0.7, 0.9], dtype=np.float32)
b = np.array([1, 2, 3], dtype=np.int32)
consume(np.where(a > 0.5, 1, 0))
