# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.reshape` reshapes its input, passed
# by position, to `shape`, passed by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (10, 3)
    assert x.dtype == tf.float32


consume(K.reshape(tf.ones([2, 3, 5]), shape=[-1, 3]))
