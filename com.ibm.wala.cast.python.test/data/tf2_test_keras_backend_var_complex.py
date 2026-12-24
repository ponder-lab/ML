# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.var` of a `complex64` input is
# its real counterpart, `float32`.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


consume(K.var(tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.complex64), axis=-1))
