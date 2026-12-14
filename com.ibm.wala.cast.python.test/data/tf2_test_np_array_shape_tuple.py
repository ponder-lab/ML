# Test: `np.array` of an ndarray's `shape`, a tuple of one Python int per axis, is as long as
# the array's rank (wala/ML#1478).
import numpy as np


def consume(t):
    return t


img = np.zeros((48, 64, 3), dtype=np.uint8)
a = np.array(img.shape).astype(np.float32)
assert a.shape == (3,)
consume(a)
