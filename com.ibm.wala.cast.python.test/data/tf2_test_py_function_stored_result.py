# A store into the list a `tf.py_function` returns keeps the stored tensor beside the function's (wala/ML#1436).
import tensorflow as tf


def consume(z):
    assert z.shape == (2,) and z.dtype == tf.int64


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int32)]


results = tf.py_function(pair, [tf.constant(1)], [tf.float32, tf.int32])
results[0] = tf.zeros((2,), tf.int64)
consume(results[0])
