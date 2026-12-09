# A dtype test conjoined with a test of another kind refines nothing (wala/ML#1443).
import numpy as np


def cast(x):
    if callable(x) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float64


consume(cast(np.ones(3)))
