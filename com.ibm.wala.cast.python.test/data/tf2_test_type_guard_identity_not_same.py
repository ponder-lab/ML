# A test `x.dtype is not np.float64` of a float64 array is true at run time, so the conversion alone returns (wala/ML#1078).
import numpy as np


def to_int32_unless_float64(x):
    if x.dtype is not np.float64:
        return x.astype(np.int32)
    return x


def consume(x):
    assert x.shape == (2, 3) and x.dtype == np.int32


consume(to_int32_unless_float64(np.zeros((2, 3))))
