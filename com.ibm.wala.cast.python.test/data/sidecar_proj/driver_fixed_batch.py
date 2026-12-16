# Fixture for an annotation that names an axis the analysis resolves to one fixed number
# (wala/ML#1506).
#
# `make` is only ever called with a batch of 10, so the analysis holds the leading axis as 10. An
# entry naming that axis says its size changes from call to call, which contradicts the one size
# the analysis holds, so the entry still conflicts.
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
