# Test: A store into an element of an element of an array writes the array (wala/ML#1491).
import numpy as np


def store(a):
    row = a[0]
    cell = row[1]
    cell[0] = 0.0


a = np.ones((2, 3, 4))
store(a)
assert a[0, 1, 0] == 0.0
