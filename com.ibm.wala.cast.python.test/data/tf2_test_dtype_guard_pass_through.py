# A dtype guard's array test of what an op whose summary returns its argument makes is not decided
# for the argument's array, as the op makes a tensor of it, so its float64 survives the guard
# (wala/ML#1526).
import numpy as np
import tensorflow as tf


def consume(x):
    assert x.shape == (2,) and x.dtype == tf.float64


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


Graph(tf.math.lgamma(np.array([1.0, 2.0])))
