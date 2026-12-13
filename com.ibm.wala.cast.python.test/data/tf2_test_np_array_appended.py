# Test: `np.array` of a list a loop grows with `append`, every element of which has shape `(10,)`.
# The list's length is a count the analysis does not compute, so the result's leading axis is
# unresolved and its trailing axis is the elements' (wala/ML#1358).
import numpy as np


def consume(t):
    return t


def generate(samples):
    x = []
    for sample in samples:
        data = np.zeros(10)
        to_cut = data / 2.0
        x.append(to_cut)
    x = np.array(x, "float32")
    assert x.shape == (2, 10), x.shape
    assert x.dtype == np.float32, x.dtype
    consume(x)


generate(["a", "b"])
