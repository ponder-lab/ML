# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.mean` reduces its input, passed by position, over
# `axis` and `keepdims` passed by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (1, 1, 4)
    assert x.dtype == tf.float32


consume(K.mean(tf.ones([2, 3, 4]), axis=[0, 1], keepdims=True))
