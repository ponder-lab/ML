# Test https://github.com/wala/ML/issues/1561: `np.random.random_sample`, the older name of `np.random.random`,
# draws the same `float64` array.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (2, 3)


consume(np.random.random_sample((2, 3)))
