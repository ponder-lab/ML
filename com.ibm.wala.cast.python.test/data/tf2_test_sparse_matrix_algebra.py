# Test https://github.com/wala/ML/issues/1053 and https://github.com/wala/ML/issues/1418: the algebra
# of `tf_sparse`'s `SparseMatrix` is the library's own, which returns another `SparseMatrix`.
import tensorflow as tf
import tf_sparse as tfs


def consume_matrix(x):
    assert isinstance(x, tfs.SparseMatrix)


def consume_sum(x):
    assert isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (3, 3)
    assert x.dtype == tf.float32


def consume_negated(x):
    assert isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (3, 3)
    assert x.dtype == tf.float32


def consume_product(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.float32


# Each matrix is also passed to a call, so the analysis keeps the objects it may be.
adj = tfs.eye(3)
other = tfs.eye(3)
consume_matrix(adj)
consume_matrix(other)

consume_sum(adj + other)
consume_negated(-adj)
consume_product(adj @ tf.ones([3, 2]))
