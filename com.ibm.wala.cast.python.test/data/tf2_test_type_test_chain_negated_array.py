# Test a negated type test on one value whose other path returns the value (wala/ML#1053): an array
# the program's arithmetic makes skips the negated test's arm.
import numpy as np
import tensorflow as tf


def kind(x):
    if not isinstance(x, np.ndarray):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (2, 2)


consume(kind(np.array([[0, 1], [1, 0]]) + 1))
