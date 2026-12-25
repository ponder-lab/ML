# Test https://github.com/wala/ML/issues/1561: A `RandomState` instance's `random_sample` draws as
# `np.random.random_sample` does.
import numpy as np


def consume(x):
    assert x.dtype == np.float64
    assert x.shape == (4,)


consume(np.random.RandomState(0).random_sample(4))
