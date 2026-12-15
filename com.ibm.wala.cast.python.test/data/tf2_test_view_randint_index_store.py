# Test: A store into an element of an array read by the scalar `np.random.randint` returns, a rank-0 index, writes the array (wala/ML#1491).
import numpy as np


def store(a):
    row = a[np.random.randint(2)]
    row[0] = 0.0


a = np.ones((2, 3))
store(a)
assert (a[:, 0] == 0.0).any()
