# Test https://github.com/wala/ML/issues/1561: `np.random.random` with an explicit `None` size draws a single Python
# `float`, as omitting `size` does.
import numpy as np


def consume(x):
    assert isinstance(x, float)


consume(np.random.random(None))
