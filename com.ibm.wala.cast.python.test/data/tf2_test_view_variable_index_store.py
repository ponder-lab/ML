# Test: A store into an element of an array read by an integer index held in a variable writes the array (wala/ML#1491).
import numpy as np


def store(a, i):
    row = a[i]
    row[0] = 0.0


a = np.ones((2, 3))
store(a, 1)
assert a[1, 0] == 0.0
