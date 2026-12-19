# Test https://github.com/wala/ML/issues/1418: `@` multiplies tensors as matrices, not elementwise.
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (2, 5)
    assert x.dtype == tf.float32


consume(tf.ones([2, 3]) @ tf.ones([3, 5]))
