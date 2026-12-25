# Test https://github.com/wala/ML/issues/1561: `np.random.random` with a positional `size` list draws a `float64`
# array of that shape.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (3, 10, 4)


consume(np.random.random([3, 10, 4]))
