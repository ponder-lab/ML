# Test https://github.com/wala/ML/issues/1053: a Python number is no `tf.sparse.SparseTensor`, so a
# value that may be a number or a dense tensor never takes the sparse arm.
import sys

import tensorflow as tf


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def sample(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


index = tf.constant([2, 0, 1])
data = tf.constant([5, 6, 7], dtype=tf.int32) if len(sys.argv) > 0 else 5
for _ in range(2):
    data = sample(data, index)
consume(data)
