# Test https://github.com/wala/ML/issues/1560: `tf.reduce_any` of a Python list of `bool` values
# gives a `bool` scalar.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.bool
    assert x.shape == ()


consume(tf.reduce_any([True, False]))
