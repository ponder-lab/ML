# A `tf.py_function` with a list `Tout` returns one tensor per entry, each of its own dtype (wala/ML#1436).
import tensorflow as tf


def consume_first(x):
    assert x.dtype == tf.int32


def consume_second(y):
    assert y.dtype == tf.float32


def pair(s):
    return [len(s.numpy())], [float(len(s.numpy()))]


x, y = tf.py_function(pair, [tf.constant("ab")], [tf.int32, tf.float32])
consume_first(x)
consume_second(y)
