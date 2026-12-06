# A reshape to a shape with the same number of elements reports nothing (wala/ML#1392).
import tensorflow as tf


def reshape_valid():
    x = tf.ones([2, 3])
    y = tf.reshape(x, [3, 2])
    assert y.shape == (3, 2) and y.dtype == tf.float32


reshape_valid()
