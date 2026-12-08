# A 2D convolution of an input whose rank is not 4 fails (wala/ML#1392). Eagerly, it aborts the
# process in TensorFlow 2.9.3 rather than raising, so it runs traced, where it raises `ValueError`.
import tensorflow as tf


@tf.function
def conv2d_rank3():
    return tf.nn.conv2d(tf.ones([5, 5, 1]), tf.ones([2, 2, 1, 1]), 1, "VALID")


try:
    conv2d_rank3()
except ValueError:
    pass
else:
    raise AssertionError("A 2D convolution of a rank-3 input must fail.")
