# Fixture for an annotation that names an axis the analysis resolves to a number at one call and
# cannot compute at another (wala/ML#1506).
#
# `make` is called with a batch of 10 and with a batch that may be set from the environment, which
# the analysis holds as `Unresolved`: a fixed size it could not compute, which may or may not be 10. Nothing shows
# the axis is one fixed size, so an entry naming it keeps the 10 and fills the other axis.
import os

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
for labels in data:
    out = make(int(os.environ.get("BATCH", len(labels))))
    assert out.shape == (len(labels), 4)
    assert out.dtype == np.float32
