# A subscript whose receiver may be a builtin function, in an arm that runs only for the array (wala/ML#1448).
import numpy as np


def consume(x):
    assert x.shape == () and x.dtype == np.float64


def pick(f):
    if not callable(f):
        consume(f[0])


pick(np.ones(3))
pick(len)
