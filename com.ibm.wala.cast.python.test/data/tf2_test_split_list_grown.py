import tensorflow as tf


def f(x):
    assert x.shape == (3, 4)
    assert x.dtype == tf.float32


parts = [tf.ones([4]), tf.ones([4])]
parts.append(tf.ones([4]))
pieces = tf.split(parts, 1)
f(pieces[0])
