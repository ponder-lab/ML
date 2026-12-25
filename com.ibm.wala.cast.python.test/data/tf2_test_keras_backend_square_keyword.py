# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.square` squares its input, passed
# by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.int32


consume(K.square(x=tf.ones([2, 3], dtype=tf.int32)))
