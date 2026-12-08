import tensorflow as tf


def f(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


def negate(flag):
    v = tf.ones([2, 3]) if flag else tf.zeros([2, 3])
    return -v


f(negate(True))
