# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.mean` reduces its input, passed by keyword, over
# `axis`.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


consume(K.mean(x=tf.ones([2, 3, 4]), axis=-1))
