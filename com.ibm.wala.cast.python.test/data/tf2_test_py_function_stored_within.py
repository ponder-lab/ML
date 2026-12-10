# A read before one position of the list a `tf.py_function` returns is stored into another reads that position's own tensor (wala/ML#1451).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.float32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int64)]


out = tf.py_function(pair, [tf.constant(1)], [tf.float32, tf.int64])
consume(out[0])
out[0] = out[1]
