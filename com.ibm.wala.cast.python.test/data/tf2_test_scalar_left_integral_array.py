# Test https://github.com/wala/ML/issues/1472: a Python float the analysis does not fold, on the
# left of an integral NumPy array, promotes the result to float64, as NumPy does.
import numpy as np


def consume(a):
    assert isinstance(a, np.ndarray)
    assert a.shape == (2,)
    assert a.dtype == np.float64


class Smoothed:

    def __init__(self, rho=1):
        self._rho = rho

    def scale(self, counts):
        return (0.5 / self._rho) * counts


consume(Smoothed().scale(np.ones([2], dtype=np.int64)))
