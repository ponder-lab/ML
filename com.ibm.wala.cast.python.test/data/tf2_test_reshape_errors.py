# The errors the reshape check reports (wala/ML#1392). A `# expect <severity>: <message>` comment
# states an error expected on the next line, and a line without one expects none. Each must-fail
# reshape is checked to fail as TensorFlow runs it, and each valid one to give its shape and dtype.
import tensorflow as tf


def reshape_mismatch():
    x = tf.ones([2, 3])
    try:
        # expect Warning: Cannot reshape float32[2][3] to float32[4][2]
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
    # TODO: wala/ML#1184; the reshape is valid, so once the check compares element counts, nothing
    # is expected here.
    # expect Warning: Cannot reshape int32 to int32[1]
    b = tf.reshape(a, [1])
    assert b.shape == (1,) and b.dtype == tf.int32


reshape_mismatch()
reshape_valid()
reshape_inferred()
reshape_scalar()
