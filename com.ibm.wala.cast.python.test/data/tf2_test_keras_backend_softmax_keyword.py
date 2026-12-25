# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.softmax` computes the softmax of
# its input along `axis`, both passed by keyword.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float64


consume(K.softmax(x=tf.ones([2, 3], dtype=tf.float64), axis=0))
