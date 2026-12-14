# Test: a slice of an ndarray's `shape` is a tuple of Python ints, not a tensor, so a function it
# is passed to has no tensor parameter (wala/ML#1478).
import numpy as np


def consume(s):
    assert isinstance(s, tuple) and s == (48, 64)
    return s


img = np.zeros((48, 64, 3), dtype=np.uint8)
consume(img.shape[:2])
