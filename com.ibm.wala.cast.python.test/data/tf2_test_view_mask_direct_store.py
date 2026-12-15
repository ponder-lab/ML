# Test: A store into an array by a boolean mask, `a[mask] = v`, writes the array (wala/ML#1493).
import numpy as np


def store(a):
    a[a > 0] = 0.0


a = np.ones((3, 2))
store(a)
assert (a == 0.0).all()
