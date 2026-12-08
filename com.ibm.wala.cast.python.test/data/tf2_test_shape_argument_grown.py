import tensorflow as tf


def f(a):
    assert a.shape == (2, 3)
    assert a.dtype == tf.float32


shape = [2]
shape.append(3)
f(tf.zeros(shape))
