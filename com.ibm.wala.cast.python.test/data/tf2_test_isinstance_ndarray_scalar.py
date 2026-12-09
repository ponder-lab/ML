# A NumPy scalar's astype is no ndarray, so an isinstance test against np.ndarray of one fails and the
# other arm runs (wala/ML#1443).
import numpy as np


def pick(x):
    if isinstance(x, np.ndarray):
        return np.zeros(3, dtype=np.int64)
    return np.ones(3)


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float64


consume(pick(np.float64(1.0).astype(np.float32)))
