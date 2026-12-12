# An array arithmetic makes of a float32 array, beside a float64 array, both of which a
# constructor's helper converts under a dtype test, reaches the consumer as float32 (wala/ML#1053).
import numpy as np


def consume(x):
    assert x.shape == (4, 3) and x.dtype == np.float32


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


x = np.ones((4, 3)).astype(np.float32)
inv_sum_x = 1.0 / np.sum(x, axis=-1, keepdims=True)
x *= inv_sum_x
Graph(np.zeros((4, 3)))
Graph(x)
