# Test: A store into an element of an array, `a[0]`, writes the array, whose memory the element shares (wala/ML#1491).
import numpy as np


def store(a):
    row = a[0]
    row[0] = 0.0


a = np.ones((2, 3))
store(a)
assert a[0, 0] == 0.0
