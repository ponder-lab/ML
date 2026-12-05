import tensorflow as tf


def f(a):
    assert a.shape == (10, 2)
    assert a.dtype == tf.int32


n = 10
f(tf.constant([[1, 2] for x in range(n)]))
