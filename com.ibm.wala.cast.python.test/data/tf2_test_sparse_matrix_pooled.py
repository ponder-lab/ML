# Test https://github.com/wala/ML/issues/1418: a matrix pooled by a `SparseMatrix` assignment, `S^T A S`, is dense.
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert not isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (4, 4)
    assert x.dtype == tf.float32


index = tf.constant([[0, 1, 2], [1, 2, 0]])
# Integer values, which the constructor casts to `float32`.
s = tfs.SparseMatrix(index, tf.constant([1, 2, 3]), shape=[3, 4])
a = tfs.SparseMatrix(index, tf.constant([1.0, 2.0, 3.0]), shape=[3, 3]).to_dense()
consume(s.transpose() @ a @ s)
