# Test: A store into a subscript of several dimensions, `z[:, 0] = v`, is a subscript store keyed by the tuple of the dimensions (wala/ML#1130).
import numpy as np


def store(z, v):
    z[:, 0] = v


z = np.ones((2, 3))
store(z, 0.0)
assert z[0, 0] == 0.0 and z[1, 0] == 0.0 and z[0, 1] == 1.0
