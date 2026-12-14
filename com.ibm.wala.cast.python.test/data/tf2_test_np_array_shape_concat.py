# Test: `np.array` of a concatenation of ndarrays' `shape`s is as long as their ranks' sum
# (wala/ML#1478).
import numpy as np


def consume(t):
    return t


img = np.zeros((48, 64, 3), dtype=np.uint8)
a = np.array(img.shape + img.shape).astype(np.float32)
assert a.shape == (6,)
consume(a)
