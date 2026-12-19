# Test https://github.com/wala/ML/issues/1418: a `SparseMatrix` whose `shape` is omitted takes its extents from its index.
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (3, 3)
    assert x.dtype == tf.float32


index = tf.constant([[0, 1, 2], [1, 2, 0]])
s = tfs.SparseMatrix(index, tf.constant([1.0, 2.0, 3.0]))
consume(s)
