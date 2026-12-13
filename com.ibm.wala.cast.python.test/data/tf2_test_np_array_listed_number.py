# Test: `np.array` of a one-element list of a number computed from an array's height, whose value
# the analysis does not compute, is a vector of one element (wala/ML#1478).
import numpy as np


def consume(t):
    return t


def f(img):
    h = img.shape[0]
    return np.array([h / 2]).astype(np.float32)


meta = f(np.zeros((48, 64, 3), dtype=np.uint8))
assert meta.shape == (1,) and meta.dtype == np.float32
consume(meta)
