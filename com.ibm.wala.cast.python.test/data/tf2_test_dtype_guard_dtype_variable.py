# A dtype test against a variable names no dtype the refinement reads (wala/ML#1443).
import sys

import numpy as np

DT = np.float64


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == DT:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x is True or x is len or x.dtype == np.float32


for v in [np.ones(3), np.ones(3, dtype=np.float32)]:
    consume(cast(v))
