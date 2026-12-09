# A dtype test against an attribute that names no dtype the analysis knows refines nothing (wala/ML#1443).
import numpy as np


def cast(x):
    if x.dtype == np.str_:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float64


consume(cast(np.ones(3)))
