# A conjunct that calls a function of nothing is no test of the value (wala/ML#1443).
import sys

import numpy as np


def ready():
    return len(sys.argv) > -1


def cast(x):
    if ready() and isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x is True or x is len or x.dtype == np.float32


for v in [np.ones(3), np.ones(3, dtype=np.float32)]:
    consume(cast(v))
