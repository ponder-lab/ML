# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.mean` converts a `bool` input to
# `tf.keras.backend.floatx()`, `float32` by default.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == ()
    assert x.dtype == tf.float32


consume(K.mean(tf.constant([True, False])))
