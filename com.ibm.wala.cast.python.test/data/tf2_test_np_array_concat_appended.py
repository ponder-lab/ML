# Test: `np.array` of a concatenation of a literal with a list a loop grows with `append`, whose
# length is not known, so the result's length is unresolved (wala/ML#907, wala/ML#1478).
import numpy as np


def consume(t):
    return t


def ints(n):
    xs = []
    for i in range(n):
        xs.append(i)
    return xs


a = np.array([1, 2] + ints(3)).astype(np.float32)
assert a.shape == (5,)
consume(a)
