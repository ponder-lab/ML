# Test a recursive class method that a helper calls with its parameter, reached once with features
# and once with an index (wala/ML#1052, wala/ML#1318).
import numpy as np
import tensorflow as tf


def consume_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


class Graph:
    @classmethod
    def walk(cls, x, n):
        if n > 0:
            return Graph.walk(x, n - 1)
        return tf.convert_to_tensor(x)


def walk_from(x):
    return Graph.walk(x, 2)


consume_features(walk_from(np.ones((5, 4), dtype=np.float32)))
consume_index(walk_from(np.arange(5, dtype=np.int32)))
