# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.reshape` reshapes its input to
# `shape`, both passed by position.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (5, 6)
    assert x.dtype == tf.float32


consume(K.reshape(tf.ones([2, 3, 5]), [5, 6]))
