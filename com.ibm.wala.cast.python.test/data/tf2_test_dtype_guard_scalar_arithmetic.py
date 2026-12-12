# Arithmetic on a NumPy scalar makes a scalar, no array, so a float64 scalar passes a constructor's
# helper's array test unconverted (wala/ML#1053).
import numpy as np


def consume(x):
    assert x.dtype == np.float32 or (x.shape == () and x.dtype == np.float64)


class Graph:
    def __init__(self, x):
        x = Graph.cast_x(x)
        consume(x)

    @classmethod
    def cast_x(cls, x):
        if isinstance(x, np.ndarray) and x.dtype == np.float64:
            x = x.astype(np.float32)
        return x


Graph(np.zeros((3,)))
Graph(np.float64(2.0) * np.float64(3.0))
