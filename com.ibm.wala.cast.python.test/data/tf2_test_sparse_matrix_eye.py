# Test https://github.com/wala/ML/issues/1418: `tf_sparse.eye` is a square sparse `float32` matrix.
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (3, 3)
    assert x.dtype == tf.float32


consume(tfs.eye(3))
