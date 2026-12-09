# A `tf.py_function` whose `Tout` list is built by repetition returns one tensor per entry, of the entries' dtype (wala/ML#1436).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float32


def pair(s):
    return [1.0], [2.0]


x, y = tf.py_function(pair, [tf.constant("ab")], [tf.float32] * 2)
consume(x)
