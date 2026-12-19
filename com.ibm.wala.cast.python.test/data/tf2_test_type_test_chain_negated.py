# Test a negated type test on one value whose other path returns the value (wala/ML#1053): a tensor
# the program's arithmetic makes takes the negated test's arm alone.
import numpy as np
import tensorflow as tf


def kind(x):
    if not isinstance(x, np.ndarray):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (3,)


consume(kind(tf.ones([1]) + 1))
