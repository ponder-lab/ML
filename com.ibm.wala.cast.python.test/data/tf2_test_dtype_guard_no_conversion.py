# A dtype test whose arm does not convert the value refines nothing (wala/ML#1443).
import numpy as np


def check(x):
    if x.dtype == np.float64:
        print("double")
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == np.float64


consume(check(np.ones(3)))
