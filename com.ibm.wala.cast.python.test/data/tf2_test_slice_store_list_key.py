# Test: A store by a list of indices, `z[[0, 2]] = v`, is a subscript store keyed by the list (wala/ML#1130).
import numpy as np


def store(z, v):
    z[[0, 2]] = v


z = np.ones(3)
store(z, 0.0)
assert list(z) == [0.0, 1.0, 0.0]
