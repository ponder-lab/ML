# A 2D convolution of a rank-4 input reports nothing (wala/ML#1392).
import tensorflow as tf


def conv2d_valid():
    y = tf.nn.conv2d(tf.ones([1, 5, 5, 1]), tf.ones([2, 2, 1, 1]), 1, "VALID")
    assert y.shape == (1, 4, 4, 1) and y.dtype == tf.float32


conv2d_valid()
