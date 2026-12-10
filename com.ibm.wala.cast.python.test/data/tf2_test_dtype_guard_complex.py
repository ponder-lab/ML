# A Python complex, which the helper is also called with, carries the complex128 dtype (wala/ML#1458).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert isinstance(x, complex) or x.dtype == np.float32


for v in [np.ones(3), np.ones(3, dtype=np.float32), 1j]:
    consume(cast(v))
