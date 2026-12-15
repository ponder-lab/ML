# Test: A store into a slice, `z[1:3] = v`, is a subscript store keyed by the slice object (wala/ML#1130).
import numpy as np


def store(z, v):
    z[1:3] = v


z = np.ones(4)
store(z, 0.0)
assert list(z) == [1.0, 0.0, 0.0, 1.0]
