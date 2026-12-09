# A read of the list a `tf.py_function` returns, before a store into it, reads the function's own tensor (wala/ML#1436).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.float32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int32)]


results = tf.py_function(pair, [tf.constant(1)], [tf.float32, tf.int32])
consume(results[0])
results[0] = tf.zeros((2,), tf.int64)
