# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.reshape` reshapes its input to
# `shape`, both passed by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (3, 2)
    assert x.dtype == tf.int32


consume(K.reshape(x=tf.ones([2, 3], dtype=tf.int32), shape=[3, 2]))
