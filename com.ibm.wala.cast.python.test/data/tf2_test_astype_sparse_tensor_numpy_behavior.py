# Test https://github.com/wala/ML/issues/1533: NumPy behavior gives no `astype` to a `tf.SparseTensor`, so
# a helper's `astype` converts only the array its parameter holds.
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()


def consume(x):
    assert (
        isinstance(x, tf.SparseTensor)
        and tuple(x.shape) == (5, 5)
        and x.dtype == tf.float64
    ) or (isinstance(x, np.ndarray) and x.shape == (5, 20) and x.dtype == np.float32)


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
Graph(
    tf.SparseTensor(
        indices=[[0, 0], [1, 1]],
        values=tf.ones((2,), dtype=tf.float64),
        dense_shape=[5, 5],
    )
)
