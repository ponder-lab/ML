# Test https://github.com/wala/ML/issues/1560: of an input that may be `bool` or `float32`, only the
# `bool` member gives a `tf.reduce_all` result, since a `float32` input raises.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.bool
    assert x.shape == ()


def every(x):
    consume(tf.reduce_all(x))


every(tf.constant([True, False]))

try:
    every(tf.constant([1.0, 0.0]))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("`tf.reduce_all` accepted a `float32` input.")
