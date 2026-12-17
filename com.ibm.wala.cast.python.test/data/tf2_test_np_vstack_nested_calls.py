# `np.vstack` in a helper called twice, the outer call stacking the inner one's result: each call
# has its own allocation, so the outer operand's two shapes are enumerated rather than read as the
# call's own result (wala/ML#1507).
import os

import numpy as np


def consume(t):
    pass


def cat(a, b):
    return np.vstack((a, b))


x = np.zeros((2, 1)) if os.environ.get("TALL") else np.zeros((6, 1))
y = np.zeros((3, 1))
z = np.zeros((4, 1))
outer = cat(cat(x, y), z)
assert outer.shape in ((9, 1), (13, 1))
consume(outer)
