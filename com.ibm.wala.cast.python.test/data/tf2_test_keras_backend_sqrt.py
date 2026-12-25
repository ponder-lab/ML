# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.sqrt` takes the square root of its
# input, passed by position.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2, 3, 5)
    assert x.dtype == tf.float32


consume(K.sqrt(tf.ones([2, 3, 5])))
