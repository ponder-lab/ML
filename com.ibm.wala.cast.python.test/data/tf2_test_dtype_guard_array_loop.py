# An array a loop scales, from a float64 array, is an array, so a constructor's helper converts it
# under a dtype test and the consumer reads float32 (wala/ML#1053).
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


x = np.random.randn(4, 3)
for _ in range(2):
    x = x * 2.0
Graph(x)
