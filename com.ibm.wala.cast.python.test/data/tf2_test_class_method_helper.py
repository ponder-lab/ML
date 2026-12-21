# Test a class method that a helper calls with its parameter, reached once with features and once
# with an index (wala/ML#1052).
import numpy as np
import tensorflow as tf


def consume_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


class Graph:
    @classmethod
    def cast(cls, x):
        return tf.convert_to_tensor(x)


def build(x):
    return Graph.cast(x)


consume_features(build(np.ones((5, 4), dtype=np.float32)))
consume_index(build(np.arange(5, dtype=np.int32)))
