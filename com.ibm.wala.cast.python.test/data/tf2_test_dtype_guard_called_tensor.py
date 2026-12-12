# A property that calls the value it holds when the value is a function returns, for a tensor,
# nothing the call makes, so a constructor given that property's value converts a float64 array
# under a dtype test and the consumer reads float32 (wala/ML#1053).
import types

import numpy as np
import tensorflow as tf


def consume(x):
    assert x.shape == (4, 3) and x.dtype == np.float32


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)
        self._x = x

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        elif tf.is_tensor(x) and x.dtype == tf.float64:
            x = tf.cast(x, tf.float32)
        return x

    @property
    def x(self):
        if isinstance(self._x, types.FunctionType):
            return self._x()
        else:
            return self._x


graph = Graph(np.random.randn(4, 3))
Graph(graph.x)
Graph(tf.constant(np.random.randn(4, 3)))
