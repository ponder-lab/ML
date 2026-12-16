# Fixture for an annotation that names an axis the analysis resolves to a different number at each
# call (wala/ML#1506).
#
# `make` is called with a batch of 10 and a batch of 1, so the analysis holds the leading axis as
# 10 at one call and 1 at the other, and an author, whose entry covers both, can only name it. The
# second axis is a count computed from the loaded labels, which the author can state as a number.
# Naming the first axis must not stop the number from filling the second.
import numpy as np


def consume(x):
    pass


data = [np.array([0, 3, 1]), np.array([2, 0])]
depth = np.max([np.max(labels) for labels in data]) + 1


def make(batch):
    x = np.zeros([batch, depth], dtype=np.float32)
    consume(x)
    return x


out = make(10)
assert out.shape == (10, 4)
assert out.dtype == np.float32
out = make(1)
assert out.shape == (1, 4)
assert out.dtype == np.float32
