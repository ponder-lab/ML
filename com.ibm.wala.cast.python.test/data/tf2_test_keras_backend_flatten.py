# Test https://github.com/wala/ML/issues/1558: `tf.keras.backend.flatten` reshapes its input, passed
# by position, to one axis.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert x.shape == (30,)
    assert x.dtype == tf.float32


consume(K.flatten(tf.ones([2, 3, 5])))
