# Test https://github.com/wala/ML/issues/1053: a cast of a value that may be sparse or dense may be
# either, so an `isinstance` test of it against `tf.sparse.SparseTensor` keeps both arms.
import sys

import tensorflow as tf


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def sample(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


index = tf.constant([2, 0, 1])
sparse = tf.sparse.SparseTensor(
    indices=[[0], [2]], values=tf.constant([5, 7], dtype=tf.int64), dense_shape=[3]
)
dense = tf.constant([5, 6, 7], dtype=tf.int64)
consume(sample(tf.cast(sparse if len(sys.argv) > 0 else dense, tf.int32), index))
