# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.flatten` reshapes a scalar to one
# axis of one element.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (1,)
    assert x.dtype == tf.float32


consume(K.flatten(tf.ones([])))
