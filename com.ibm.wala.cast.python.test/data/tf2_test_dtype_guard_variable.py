# A float64 variable the dtype test excludes by kind keeps its dtype (wala/ML#1443).
import tensorflow as tf


def cast(x):
    if tf.is_tensor(x) and not isinstance(x, tf.Variable) and x.dtype == tf.float64:
        x = tf.cast(x, tf.float32)
    return x


def consume(x):
    assert x.shape == (3,) and x.dtype == tf.float64


consume(cast(tf.Variable(tf.ones([3], dtype=tf.float64))))
