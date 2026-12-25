# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.flatten` reshapes its input, passed
# by keyword, to one axis.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (6,)
    assert x.dtype == tf.int32


consume(K.flatten(x=tf.ones([2, 3], dtype=tf.int32)))
