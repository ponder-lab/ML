# Test https://github.com/wala/ML/issues/1561: A `RandomState` instance's `random` draws as `np.random.random`
# does.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (2, 3)


consume(np.random.RandomState(0).random((2, 3)))
