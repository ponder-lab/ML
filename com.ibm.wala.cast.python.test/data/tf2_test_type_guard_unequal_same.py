# A test `x.dtype != np.float64` of a float64 array is false, so the conversion alone returns (wala/ML#1078).
import numpy as np


def to_int32_unless_float64(x):
    if x.dtype != np.float64:
        return x
    return x.astype(np.int32)


def consume(x):
    assert x.shape == (2, 3) and x.dtype == np.int32


consume(to_int32_unless_float64(np.zeros((2, 3))))
