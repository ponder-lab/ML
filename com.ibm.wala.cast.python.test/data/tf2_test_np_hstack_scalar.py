# `np.hstack` raises a scalar to shape (1,) before it joins it (wala/ML#1008).
import numpy as np


def consume(t):
    pass


joined = np.hstack((np.float64(1.0), np.zeros(2)))
assert joined.shape == (3,) and joined.dtype == np.float64
consume(joined)
