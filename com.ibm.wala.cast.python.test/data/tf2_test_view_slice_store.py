# Test: A store into a slice of an array, `a[1:3]`, writes the array, whose memory the slice shares (wala/ML#1491).
import numpy as np


def store(a):
    part = a[1:3]
    part[0] = 0.0


a = np.ones(4)
store(a)
assert a[1] == 0.0
