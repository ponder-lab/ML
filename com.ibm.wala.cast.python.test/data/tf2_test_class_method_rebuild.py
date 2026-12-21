# Test a graph rebuilt in a loop from its own copy, which a method of the graph constructs, reached
# once with features and once with an index (wala/ML#1052).
import numpy as np
import tensorflow as tf


def consume_features(t):
    assert t.dtype == tf.float32 and t.shape == (5, 4)


def consume_index(t):
    assert t.dtype == tf.int32 and t.shape == (5,)


class Graph:
    def __init__(self, x):
        self.x = Graph.cast(x)

    @classmethod
    def cast(cls, x):
        return tf.convert_to_tensor(x)

    def copy(self):
        return Graph(self.x)


def rebuild(graph, n):
    for _ in range(n):
        graph = graph.copy()
    return graph.x


consume_features(rebuild(Graph(np.ones((5, 4), dtype=np.float32)), 3))
consume_index(rebuild(Graph(np.arange(5, dtype=np.int32)), 3))
