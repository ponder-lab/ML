# Test: An augmented store into a slice, `z[1:3] += v`, reads the slice by the slice object, applies the operator and stores the result (wala/ML#1130).
import numpy as np


def store(z, v):
    z[1:3] += v


z = np.ones(4)
store(z, 1.0)
assert list(z) == [1.0, 2.0, 2.0, 1.0]
