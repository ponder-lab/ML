# Test https://github.com/wala/ML/issues/1418: `@=` multiplies as `@` does.
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (2, 5)
    assert x.dtype == tf.float32


x = tf.ones([2, 3])
x @= tf.ones([3, 5])
consume(x)
