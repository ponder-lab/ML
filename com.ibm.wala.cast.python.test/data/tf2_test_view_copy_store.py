# Test: A store into an array read by a list of indices, `a[[0, 1]]`, a copy, does not write the array (wala/ML#1491).
import numpy as np


def store(a):
    rows = a[[0, 1]]
    rows[0] = 0.0


a = np.ones((2, 3))
store(a)
assert a[0, 0] == 1.0
