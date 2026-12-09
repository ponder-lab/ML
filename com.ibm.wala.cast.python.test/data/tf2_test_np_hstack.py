# `np.hstack` joins arrays along their second axis, or along their first when they are of rank 1,
# with NumPy's dtype promotion (wala/ML#1008).
import numpy as np


def consume_matrices(t):
    pass


def consume_vectors(t):
    pass


def consume_promoted(t):
    pass


matrices = np.hstack(
    (np.zeros((2, 3), dtype=np.float32), np.ones((2, 4), dtype=np.float32))
)
assert matrices.shape == (2, 7) and matrices.dtype == np.float32
consume_matrices(matrices)

vectors = np.hstack((np.zeros(3), np.ones(2)))
assert vectors.shape == (5,) and vectors.dtype == np.float64
consume_vectors(vectors)

promoted = np.hstack(
    [np.zeros((2, 3), dtype=np.float32), np.ones((2, 1), dtype=np.int64)]
)
assert promoted.shape == (2, 4) and promoted.dtype == np.float64
consume_promoted(promoted)
