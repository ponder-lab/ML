# Test a dtype test whose false edge rejoins its true edge (wala/ML#1527): the test may hold past the
# join, so a float64 array keeps its dtype on the path that converts nothing.
import sys

import numpy as np


def cast_x(x, flag):
    if x.dtype == np.float64:
        print("A float64 array.")
    if flag:
        x = np.zeros([1], np.int32)
    return x


def consume(v):
    assert v.dtype == np.float64 and v.shape == (4, 3)


consume(cast_x(np.random.randn(4, 3), len(sys.argv) > 5))
