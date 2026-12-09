# Two calls of `tf.py_function` with swapped `Tout` lists each return their own dtypes (wala/ML#1436).
import tensorflow as tf


def consume_ints_first(x):
    assert x.dtype == tf.int32


def consume_floats_first(x):
    assert x.dtype == tf.float32


def pair(s):
    return [len(s.numpy())], [float(len(s.numpy()))]


def swapped(s):
    return [float(len(s.numpy()))], [len(s.numpy())]


def ints_first(s):
    x, y = tf.py_function(pair, [s], [tf.int32, tf.float32])
    consume_ints_first(x)


def floats_first(s):
    x, y = tf.py_function(swapped, [s], [tf.float32, tf.int32])
    consume_floats_first(x)


ints_first(tf.constant("ab"))
floats_first(tf.constant("ab"))
