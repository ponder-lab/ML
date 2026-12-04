# The errors the convolution check reports (wala/ML#1392). A `# expect <severity>: <message>`
# comment states an error expected on the next line, and a line without one expects none. Each must-fail
# convolution is checked to fail as TensorFlow runs it, and each valid one to give its shape and
# dtype.
import tensorflow as tf


# Eagerly, a convolution of an input of the wrong rank aborts the process in TensorFlow 2.9.3 rather
# than raising, so the must-fail convolutions run traced, where they raise `ValueError`.
@tf.function
def conv2d_rank3():
    # TODO: wala/ML#1396; the convolution check reports nothing, so no error is expected here yet,
    # where a convolution error is once the check reads the input again.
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
    # TODO: wala/ML#1396; the convolution check reports nothing, so no error is expected here yet,
    # where a convolution error is once the check reads the input again.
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


conv2d_mismatch()
conv2d_valid()
conv3d_mismatch()
conv3d_valid()
