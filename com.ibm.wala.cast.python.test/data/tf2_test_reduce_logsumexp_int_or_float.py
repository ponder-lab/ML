# Test https://github.com/wala/ML/issues/1559: of an input that may be `float32` or `int32`, only
# the `float32` member gives a `tf.reduce_logsumexp` result, since an integer input raises.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32
    assert x.shape == ()


def total(x):
    consume(tf.reduce_logsumexp(x))


total(tf.constant([1.0, 2.0]))

try:
    total(tf.constant([1, 2]))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("`tf.reduce_logsumexp` accepted an `int32` input.")
