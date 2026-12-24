# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.var`'s result is typed where
# another operation reads it as an operand.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


consume(tf.square(K.var(tf.ones([2, 3, 4]), axis=-1)))
