import tensorflow as tf


def f(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


def negate(v):
    return -v


def run(flag):
    return negate(tf.ones([2, 3]) if flag else len("ab"))


f(tf.convert_to_tensor(run(True)))
