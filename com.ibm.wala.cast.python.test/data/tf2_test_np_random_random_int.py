# Test https://github.com/wala/ML/issues/1561: `np.random.random` with an integer `size` draws a rank-1 `float64`
# array of that length.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (4,)


consume(np.random.random(4))
