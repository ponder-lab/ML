# A dense tensor fails an isinstance test against np.ndarray, so the array arm's result does not reach
# the consumer (wala/ML#1443).
import numpy as np
import tensorflow as tf


def pick(x):
    if isinstance(x, np.ndarray):
        return np.zeros(3, dtype=np.int64)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == tf.float32


consume(pick(tf.ones([3])))
