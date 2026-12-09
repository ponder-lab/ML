# A dtype test with the dtype on the left refines as one with it on the right (wala/ML#1443).
import sys

import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and np.float64 == x.dtype:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x is True or x is len or x.dtype == np.float32


for v in [np.ones(3), np.ones(3, dtype=np.float32)]:
    consume(cast(v))
