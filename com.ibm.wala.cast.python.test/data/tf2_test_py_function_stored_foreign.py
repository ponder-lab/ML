# A read before another function's tensor is stored into the list a `tf.py_function` returns reads the list's own tensor (wala/ML#1451).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.float32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int64)]


def other_pair(x):
    return [tf.cast(x, tf.int32), tf.cast(x, tf.float32)]


out = tf.py_function(pair, [tf.constant(1)], [tf.float32, tf.int64])
other = tf.py_function(other_pair, [tf.constant(1)], [tf.int32, tf.float32])
consume(out[0])
out[0] = other[0]
