# `np.hstack` joins two 1-D arrays along their first axis (wala/ML#1008).
import numpy as np


def consume(t):
    pass


joined = np.hstack((np.zeros(3), np.ones(2)))
assert joined.shape == (5,) and joined.dtype == np.float64
consume(joined)
