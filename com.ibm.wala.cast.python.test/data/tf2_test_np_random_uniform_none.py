# Test https://github.com/wala/ML/issues/1561: `np.random.uniform` with an explicit `None` size
# draws a single Python `float`, as omitting `size` does.
import numpy as np


def consume(x):
    assert isinstance(x, float)


consume(np.random.uniform(0.0, 1.0, None))
