# Test: A store into an array by an array of indices, `a[idx] = v`, writes the array (wala/ML#1493).
import numpy as np


def store(a):
    a[np.random.choice(3, 2, replace=False)] = 0.0


a = np.ones((3, 2))
store(a)
assert (a == 0.0).any()
