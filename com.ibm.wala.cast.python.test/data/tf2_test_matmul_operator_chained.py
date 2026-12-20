# Test https://github.com/wala/ML/issues/1418: a chain of `@` multiplies left to right.
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (2, 5)
    assert x.dtype == tf.float32


consume(tf.ones([2, 3]) @ tf.ones([3, 4]) @ tf.ones([4, 5]))
