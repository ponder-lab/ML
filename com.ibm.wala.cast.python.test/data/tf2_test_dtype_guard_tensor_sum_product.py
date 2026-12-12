# The product of a row of the sum of an array and a tensor is a tensor, so the float64 product
# passes a constructor's helper's array test unconverted, though the analysis sees no object for
# the tensor (wala/ML#1053).
import numpy as np
import tensorflow as tf


def consume(x):
    assert x.shape == (2,) and x.dtype in (np.float32, np.float64)


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


t = tf.math.lgamma(tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float64))
Graph((np.ones((2, 2)) + t)[0] * 2.0)
