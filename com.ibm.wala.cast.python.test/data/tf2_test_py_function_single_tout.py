# A `tf.py_function` with a single `Tout` returns one tensor of that dtype (wala/ML#1436).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.int32


def one(s):
    return [len(s.numpy())]


consume(tf.py_function(one, [tf.constant("ab")], tf.int32))
