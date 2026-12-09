# `np.hstack` joins two matrices along their second axis (wala/ML#1008).
import numpy as np


def consume(t):
    pass


joined = np.hstack(
    (np.zeros((2, 3), dtype=np.float32), np.ones((2, 4), dtype=np.float32))
)
assert joined.shape == (2, 7) and joined.dtype == np.float32
consume(joined)
