# An operation on a helper's refined result reads the refined dtype (wala/ML#1446).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float32


consume(cast(np.ones(3)) * np.float32(2.0))
