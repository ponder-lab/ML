# The errors the analysis has checks for (wala/ML#1392): a reshape to a shape with a different
# number of elements, and a convolution of an input whose rank is not the convolution's
# (wala/ML#1396: that check reports nothing today). Each must-fail operation is checked to fail as
# TensorFlow runs it, and each valid one to give the shape and dtype the test expects.
import tensorflow as tf


def reshape_mismatch():
    x = tf.ones([2, 3])
    try:
        y = tf.reshape(x, [4, 2])
    except tf.errors.InvalidArgumentError:
        return
    raise AssertionError("Reshaping 6 values to 8 must fail.")


def reshape_valid():
    x = tf.ones([2, 3])
    y = tf.reshape(x, [3, 2])
    assert y.shape == (3, 2) and y.dtype == tf.float32


def reshape_inferred():
    x = tf.ones([2, 3])
    y = tf.reshape(x, [-1])
    assert y.shape == (6,) and y.dtype == tf.float32


def reshape_scalar():
    a = tf.constant(1)
    b = tf.reshape(a, [1])
    assert b.shape == (1,) and b.dtype == tf.int32


# Eagerly, a convolution of an input of the wrong rank aborts the process in TensorFlow 2.9.3 rather
# than raising, so the must-fail convolutions run traced, where they raise `ValueError`.
@tf.function
def conv2d_rank3():
    return tf.nn.conv2d(tf.ones([5, 5, 1]), tf.ones([2, 2, 1, 1]), 1, "VALID")


def conv2d_mismatch():
    try:
        conv2d_rank3()
    except ValueError:
        return
    raise AssertionError("A 2D convolution of a rank-3 input must fail.")


def conv2d_valid():
    y = tf.nn.conv2d(tf.ones([1, 5, 5, 1]), tf.ones([2, 2, 1, 1]), 1, "VALID")
    assert y.shape == (1, 4, 4, 1) and y.dtype == tf.float32


@tf.function
def conv3d_rank4():
    return tf.nn.conv3d(
        tf.ones([4, 4, 4, 1]), tf.ones([2, 2, 2, 1, 1]), [1, 1, 1, 1, 1], "VALID"
    )


def conv3d_mismatch():
    try:
        conv3d_rank4()
    except ValueError:
        return
    raise AssertionError("A 3D convolution of a rank-4 input must fail.")


def conv3d_valid():
    y = tf.nn.conv3d(
        tf.ones([1, 4, 4, 4, 1]), tf.ones([2, 2, 2, 1, 1]), [1, 1, 1, 1, 1], "VALID"
    )
    assert y.shape == (1, 3, 3, 3, 1) and y.dtype == tf.float32


reshape_mismatch()
reshape_valid()
reshape_inferred()
reshape_scalar()
conv2d_mismatch()
conv2d_valid()
conv3d_mismatch()
conv3d_valid()
