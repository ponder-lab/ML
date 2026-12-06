import tensorflow as tf


def f(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


reg = [0.0]
reg.append(tf.ones([2]))
s = sum(reg)
f(tf.identity(s))
