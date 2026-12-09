# An operation on a refined value in the helper itself reads the refined dtype (wala/ML#1446).
import numpy as np


def scale(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x * np.float32(2.0)


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float32


consume(scale(np.ones(3)))
