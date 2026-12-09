# A list, which the helper is also called with, carries no dtype (wala/ML#1443).
import numpy as np


def cast(x):
    if isinstance(x, np.ndarray) and x.dtype == np.float64:
        x = x.astype(np.float32)
    return x


def consume(x):
    assert (
        x is None
        or isinstance(x, (str, list, float, int))
        or x.dtype in (np.float32, np.float64, np.int64)
    )


for v in [np.ones(3), np.ones(3, dtype=np.float32), [1, 2]]:
    consume(cast(v))
