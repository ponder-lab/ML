# Python constants beside a float64 array carry no float64, so they keep the refinement (wala/ML#1443).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x is None or isinstance(x, (float, int)) or x.dtype == np.float32


for v in [np.ones(3), 2.0, None, 3]:
    consume(cast(v))
