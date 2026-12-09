# A test `x.dtype is np.float32` of a float64 array is false, so the array returns unconverted (wala/ML#1078).
import numpy as np


def to_int32_if_float32(x):
    if x.dtype is np.float32:
        return x.astype(np.int32)
    return x


def consume(x):
    assert x.shape == (2, 3) and x.dtype == np.float64


consume(to_int32_if_float32(np.zeros((2, 3))))
