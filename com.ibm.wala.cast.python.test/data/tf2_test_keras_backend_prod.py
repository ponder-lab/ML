# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.prod` reduces its whole input to a scalar when no
# `axis` is given, keeping its dtype.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == ()
    assert x.dtype == tf.int32


consume(K.prod(tf.ones([2, 3, 4], dtype=tf.int32)))
