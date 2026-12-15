# Test: A store into an element of an array read by the index `random.randrange` returns writes the array (wala/ML#1491).
import random

import numpy as np


def store(a):
    row = a[random.randrange(2)]
    row[0] = 0.0


a = np.ones((2, 3))
store(a)
assert (a[:, 0] == 0.0).any()
