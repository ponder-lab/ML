import numpy as np


def f(a):
    assert a.dtype == np.int64


def build(items):
    for i, item in enumerate(items):
        full = np.full([3], i)
        assert full.shape == (3,)
        assert full.dtype == np.int64
        f(full)


build([object() for _ in range(2)])
