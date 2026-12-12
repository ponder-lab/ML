# An object of a class the program defines, which carries a float64 dtype but is no array, fails a
# constructor's helper's array test, so beside it a float64 array keeps its dtype (wala/ML#1053).
import numpy as np


def consume(x):
    assert x.dtype in (np.float32, np.float64)


class Features:
    dtype = np.float64


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


Graph(np.random.randn(4, 3))
Graph(Features())
