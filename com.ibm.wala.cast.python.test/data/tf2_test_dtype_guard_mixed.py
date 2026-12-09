# A helper called with a float64 and a float32 array returns float32 for both (wala/ML#1443).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float32


consume(cast(np.ones(3)))
consume(cast(np.zeros(3, dtype=np.float32)))
