# A float64 array `np.random.randn` draws with dimensions, which a constructor's helper converts
# under a dtype test, reaches the consumer as float32 (wala/ML#1053).
import numpy as np


def consume(x):
    assert x.shape == (5, 20) and x.dtype == np.float32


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
