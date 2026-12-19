# Test https://github.com/wala/ML/issues/1418: `@` multiplies NumPy arrays as matrices, giving an array.
import numpy as np


def consume(x):
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == np.float64


consume(np.ones((2, 3)) @ np.ones((3, 4)))
