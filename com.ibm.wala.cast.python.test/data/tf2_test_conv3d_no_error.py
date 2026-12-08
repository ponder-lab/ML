# A 3D convolution of a rank-5 input reports nothing (wala/ML#1392).
import tensorflow as tf


def conv3d_valid():
    y = tf.nn.conv3d(
        tf.ones([1, 4, 4, 4, 1]), tf.ones([2, 2, 2, 1, 1]), [1, 1, 1, 1, 1], "VALID"
    )
    assert y.shape == (1, 3, 3, 3, 1) and y.dtype == tf.float32


conv3d_valid()
