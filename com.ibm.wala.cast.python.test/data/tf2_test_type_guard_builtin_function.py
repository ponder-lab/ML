# A dtype comparison on a value that may be a builtin function is left undecided (wala/ML#1447).
import numpy as np


def pick(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        return np.ones((2, 3), dtype=np.int64)
    return np.ones((2, 3), dtype=np.float32)


def consume(x):
    assert x.shape == (2, 3) and x.dtype in (np.int64, np.float32)


consume(pick(np.ones(3)))
consume(pick(len))
