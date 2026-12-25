# Test https://github.com/wala/ML/issues/1561: `np.random.random` without a `size` draws a single Python `float`.
import numpy as np


def consume(x):
    assert isinstance(x, float)


consume(np.random.random())
