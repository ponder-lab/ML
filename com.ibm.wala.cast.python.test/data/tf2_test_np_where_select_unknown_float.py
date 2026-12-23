# Test https://github.com/wala/ML/issues/1552: in `np.where`'s selecting form, a Python float whose
# value the analysis does not know selects into `float64`, as NumPy converts it.
import numpy as np


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == np.float64


a = np.array([0.2, 0.7, 0.9], dtype=np.float32)
s = float("0.5")
consume(np.where(a > 0.5, s, 0.0))
