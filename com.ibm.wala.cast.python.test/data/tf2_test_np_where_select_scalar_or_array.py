# Test https://github.com/wala/ML/issues/1552: in `np.where`'s selecting form, an argument that may be
# a `float32` array or a Python int selects into `float32` as the array and into `int64` as the int.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype in (np.float32, np.int64)


a = np.array([0.2, 0.7, 0.9], dtype=np.float32)
for v in [a, 1]:
    consume(np.where(a > 0.5, v, 0))
