# A `tf_sparse` identity matrix holds float32 values, so beside it a float64 array a constructor's
# helper converts under a dtype test reaches the consumer as float32 (wala/ML#1053).
import numpy as np
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert (
        isinstance(x, tfs.SparseMatrix)
        and tuple(x.shape) == (5, 5)
        and x.dtype == tf.float32
    ) or (isinstance(x, np.ndarray) and x.shape == (5, 20) and x.dtype == np.float32)


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


Graph(np.random.randn(5, 20))
Graph(tfs.eye(5))
