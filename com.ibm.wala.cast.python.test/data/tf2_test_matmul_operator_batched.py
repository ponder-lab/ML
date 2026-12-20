# Test https://github.com/wala/ML/issues/1418: `@` multiplies a batch of matrices by a matrix.
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (7, 2, 5)
    assert x.dtype == tf.float32


consume(tf.ones([7, 2, 3]) @ tf.ones([3, 5]))
