# Test https://github.com/wala/ML/issues/1418: the product of a dense tensor and a `SparseMatrix` is a dense tensor.
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert not isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == tf.float32


index = tf.constant([[0, 1, 2], [1, 2, 0]])
# Integer values, which the constructor casts to `float32`.
s = tfs.SparseMatrix(index, tf.constant([1, 2, 3]), shape=[3, 4])
consume(tf.ones([2, 3]) @ s)
