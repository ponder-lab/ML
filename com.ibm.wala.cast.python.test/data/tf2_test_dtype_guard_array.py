# A float64 array a helper converts under a dtype test reaches its caller as float32 (wala/ML#1443).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float32


consume(cast(np.ones(3)))
