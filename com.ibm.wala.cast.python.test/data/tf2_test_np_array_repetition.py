# Test: `np.array` of a repetition, `[0] * n`, whose length the analysis does not count. The
# repetition keeps its elements without an extent (wala/ML#960), which the concatenation reading of
# wala/ML#1478 leaves as it is.
import numpy as np


def consume(t):
    return t


def zeros(n):
    return np.array([0] * n).astype(np.float32)


a = zeros(5)
assert a.shape == (5,)
consume(a)
