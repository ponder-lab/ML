# Test: A store into an array read by an index whose rank the analysis cannot resolve is taken for a store into the array, though this index, an array of indices, copies (wala/ML#1493).
import json

import numpy as np


def store(a):
    rows = a[np.asarray(json.loads("[0, 1]"))]
    rows[0] = 0.0


a = np.ones((3, 2))
store(a)
assert (a == 1.0).all()
