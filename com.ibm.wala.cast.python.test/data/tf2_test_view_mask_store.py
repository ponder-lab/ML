# Test: A store into an array read by a boolean mask, advanced indexing, a copy, does not write the array (wala/ML#1491, wala/ML#1493).
import numpy as np


def store(a):
    positive = a[a > 0]
    positive[0] = 0.0


a = np.ones((3, 2))
store(a)
assert (a == 1.0).all()
