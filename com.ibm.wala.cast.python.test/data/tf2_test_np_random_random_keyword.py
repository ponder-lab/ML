# Test https://github.com/wala/ML/issues/1561: `np.random.random` with a keyword `size` tuple draws a `float64`
# array of that shape.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (2, 3)


consume(np.random.random(size=(2, 3)))
