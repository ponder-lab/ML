# A float64 array converted by a helper two calls away reaches the consumer as float32 (wala/ML#1443).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def make(v):
    return cast(v)


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float32


consume(make(np.ones(3)))
