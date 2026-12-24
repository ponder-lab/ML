# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.mean` keeps an integer input's dtype.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


consume(K.mean(tf.constant([[1, 2], [3, 4]]), axis=0))
