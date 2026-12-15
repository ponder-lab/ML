# Test: A store into the result of arithmetic over an array, a new array, does not write the array (wala/ML#1491).
import numpy as np


def store(a):
    doubled = a * 2.0
    doubled[0] = 0.0


a = np.ones((2, 3))
store(a)
assert a[0, 0] == 1.0
