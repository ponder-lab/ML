# Test https://github.com/wala/ML/issues/1552: in `np.where`'s selecting form, an argument that may be
# an `int32` array or a Python float, beside an `int32` array, selects into `int32` as the array and
# into `float64` as the float.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype in (np.int32, np.float64)


a = np.array([0.2, 0.7, 0.9], dtype=np.float32)
b = np.array([1, 2, 3], dtype=np.int32)
for v in [b, 1.0]:
    consume(np.where(a > 0.5, v, b))
