# Test https://github.com/wala/ML/issues/1422: an `isinstance` test against `tf.sparse.SparseTensor`
# of a builtin type object, whose object has no allocation site, keeps both arms.
import tensorflow as tf


def consume_densified(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def densify(value):
    if isinstance(value, tf.sparse.SparseTensor):
        return tf.zeros([2], tf.float32)
    return tf.ones([3], tf.int32)


consume_densified(densify(int))
