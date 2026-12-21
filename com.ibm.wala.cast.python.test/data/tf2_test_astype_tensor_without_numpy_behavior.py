# Test https://github.com/wala/ML/issues/1533: without NumPy behavior a tensor has no `astype`, so
# a helper's `astype` converts only the array its parameter holds.
import numpy as np
import tensorflow as tf


def consume(x):
    assert (tf.is_tensor(x) and tuple(x.shape) == (5, 5) and x.dtype == tf.float64) or (
        isinstance(x, np.ndarray) and x.shape == (5, 20) and x.dtype == np.float32
    )


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray):
            x = x.astype(np.float32)
        return x


Graph(np.random.randn(5, 20))
Graph(tf.ones((5, 5), dtype=tf.float64))
