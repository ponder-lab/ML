# Test https://github.com/wala/ML/issues/1053: an `isinstance` test against a class value that may
# be either of two decided classes, an instance of one and not of the other, keeps both arms.
import sys

import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def densify(value, cls):
    if isinstance(value, cls):
        return tf.zeros([2], tf.float32)
    return tf.ones([3], tf.int32)


sparse = tf.sparse.SparseTensor(
    indices=[[0]], values=tf.constant([1.0]), dense_shape=[3]
)
cls = tf.sparse.SparseTensor if len(sys.argv) > 5 else tfs.SparseMatrix
consume(densify(sparse, cls))
