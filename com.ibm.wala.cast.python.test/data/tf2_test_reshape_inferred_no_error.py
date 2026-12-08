# A reshape to a shape whose size is inferred, `[-1]`, reports nothing (wala/ML#1392).
import tensorflow as tf


def reshape_inferred():
    x = tf.ones([2, 3])
    y = tf.reshape(x, [-1])
    assert y.shape == (6,) and y.dtype == tf.float32


reshape_inferred()
