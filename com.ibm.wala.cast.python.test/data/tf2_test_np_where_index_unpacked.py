# Test https://github.com/wala/ML/issues/1550: the condition-only form of `np.where` over a rank-2
# condition returns one index array per axis, which a program unpacks.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == np.int64


m = np.eye(3)
rows, cols = np.where(m > 0)
consume(cols)
