import tensorflow as tf


def f(a):
    assert a.shape == (3,)
    assert a.dtype == tf.int32


m = [1, 2]
m.append(3)
f(tf.constant(m))
