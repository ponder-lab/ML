# Test https://github.com/wala/ML/issues/1418: `@` of two NumPy arrays of different dtypes promotes them as NumPy does.
import numpy as np


def consume(x):
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == np.float64


consume(np.ones((2, 3)) @ np.arange(12).reshape(3, 4))
