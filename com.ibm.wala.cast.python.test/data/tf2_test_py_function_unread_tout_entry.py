# A `Tout` entry whose dtype the analysis does not read leaves its tensor's dtype unknown (wala/ML#1436).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.int32


def pair(x):
    return [tf.cast(x, tf.float32), tf.cast(x, tf.int32)]


first, second = tf.py_function(
    pair, [tf.constant(1)], [tf.float32, tf.as_dtype("int32")]
)
consume(second)
