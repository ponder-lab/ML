# A Python bool may carry the bool dtype, so a bool dtype test declines beside one (wala/ML#1453).
import tensorflow as tf


def cast(x):
    if tf.is_tensor(x) and x.dtype == tf.bool:
        x = tf.cast(x, tf.int32)
    return x


def consume(x):
    assert x is True or x.dtype == tf.int32


for v in [tf.ones(3, dtype=tf.bool), tf.ones(3, dtype=tf.int32), True]:
    consume(cast(v))
