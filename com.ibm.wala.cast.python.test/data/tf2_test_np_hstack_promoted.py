# `np.hstack` promotes a float32 and an int64 matrix as NumPy does (wala/ML#1008).
import numpy as np


def consume(t):
    pass


joined = np.hstack(
    [np.zeros((2, 3), dtype=np.float32), np.ones((2, 1), dtype=np.int64)]
)
assert joined.shape == (2, 4) and joined.dtype == np.float64
consume(joined)
