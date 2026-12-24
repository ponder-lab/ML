# Test https://github.com/wala/ML/issues/1557: of an input that may be `float32` or `bool`, only
# the `float32` member gives a `tf.reduce_sum` result, since a `bool` input raises.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32
    assert x.shape == ()


def total(x):
    consume(tf.reduce_sum(x))


total(tf.constant([1.0, 2.0]))

try:
    total(tf.constant([True, False]))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("`tf.reduce_sum` accepted a `bool` input.")
