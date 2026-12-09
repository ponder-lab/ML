# A `tf.numpy_function` with a tuple `Tout` returns one tensor per entry, each of its own dtype (wala/ML#1436).
import numpy as np
import tensorflow as tf


def consume_first(x):
    assert x.dtype == tf.int64


def consume_second(y):
    assert y.dtype == tf.float64


def pair(a):
    return np.array([1], np.int64), np.array([2.0], np.float64)


x, y = tf.numpy_function(pair, [tf.constant(1)], (tf.int64, tf.float64))
consume_first(x)
consume_second(y)
