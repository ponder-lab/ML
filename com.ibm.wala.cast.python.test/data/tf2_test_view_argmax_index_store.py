# Test: A store into an element of an array read by the index `np.argmax` returns writes the array (wala/ML#1491).
import numpy as np


def store(a):
    row = a[np.argmax(a[:, 0])]
    row[0] = 0.0


a = np.ones((2, 3))
a[1, 0] = 2.0
store(a)
assert a[1, 0] == 0.0
