# A test `x.dtype is not np.float32` of a float64 array is true, so the conversion alone returns (wala/ML#1078).
import numpy as np


def to_int32_unless_float32(x):
    if x.dtype is not np.float32:
        return x.astype(np.int32)
    return x


def consume(x):
    assert x.shape == (2, 3) and x.dtype == np.int32


consume(to_int32_unless_float32(np.zeros((2, 3))))
