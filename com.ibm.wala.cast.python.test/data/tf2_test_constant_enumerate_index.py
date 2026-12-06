import tensorflow as tf


def f(a):
    assert a.dtype == tf.int32


def build(items):
    for i, item in enumerate(items):
        index = tf.constant(i)
        assert index.shape == ()
        assert index.dtype == tf.int32
        f(index)


build([object() for _ in range(2)])
