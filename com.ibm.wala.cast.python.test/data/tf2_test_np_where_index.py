# Test https://github.com/wala/ML/issues/1550: called with the condition alone, `np.where` returns a
# tuple of index arrays, each rank 1 and `int64`.
import numpy as np


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == np.int64


ids = np.array([1, 2, 1, 2])
consume(np.where(ids == 1)[0])
