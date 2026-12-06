import tensorflow as tf


def f(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


t = tf.ones([2, 3])
s = sum([t, 1])
f(tf.identity(s))
