# Test: A store into a slice of an element of an array, `row = a[0]; row[1:3] = v`, writes the array (wala/ML#1130, wala/ML#1491).
import numpy as np


def store(a):
    row = a[0]
    row[1:3] = 0.0


a = np.ones((2, 4))
store(a)
assert a[0, 1] == 0.0 and a[0, 2] == 0.0 and a[1, 1] == 1.0
