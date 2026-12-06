# A reshape to a shape with a different number of elements is reported (wala/ML#1392).
import tensorflow as tf


def reshape_mismatch():
    x = tf.ones([2, 3])
    try:
        y = tf.reshape(x, [4, 2])
    except tf.errors.InvalidArgumentError:
        return
    raise AssertionError("Reshaping 6 values to 8 must fail.")


reshape_mismatch()
