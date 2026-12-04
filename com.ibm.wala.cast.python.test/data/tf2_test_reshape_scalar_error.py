# A reshape of a scalar to `[1]` is valid but is reported (wala/ML#1392).
import tensorflow as tf


def reshape_scalar():
    a = tf.constant(1)
    # TODO: wala/ML#1184; the reshape is valid, so once the check compares element counts, nothing
    # is expected here.
    # expect Warning: Cannot reshape int32 to int32[1]
    b = tf.reshape(a, [1])
    assert b.shape == (1,) and b.dtype == tf.int32


reshape_scalar()
