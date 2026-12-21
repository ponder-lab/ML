# Test class methods that a helper or a constructor calls with one of its parameters, and a
# graph's copy that a method of the graph constructs, each reached once with features and once with
# an index (wala/ML#1052).
import numpy as np
import tensorflow as tf


def consume_helper_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_helper_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


def consume_constructed_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_constructed_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


def consume_copied_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_copied_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


def consume_walked_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


class Graph:
    def __init__(self, x):
        self.x = Graph.cast(x)

    @classmethod
    def cast(cls, x):
        return tf.convert_to_tensor(x)

    def copy(self):
        return Graph(self.x)

    @classmethod
    def walk(cls, x, n):
        if n > 0:
            return Graph.walk(x, n - 1)
        return tf.convert_to_tensor(x)


def build(x):
    return Graph.cast(x)


def walk_from(x):
    return Graph.walk(x, 2)


features = np.ones((5, 4), dtype=np.float32)
index = np.arange(5, dtype=np.int32)

consume_helper_features(build(features))
consume_helper_index(build(index))

consume_constructed_features(Graph(features).x)
consume_constructed_index(Graph(index).x)

consume_copied_features(Graph(features).copy().x)
consume_copied_index(Graph(index).copy().x)

walk_from(features)
consume_walked_index(walk_from(index))
