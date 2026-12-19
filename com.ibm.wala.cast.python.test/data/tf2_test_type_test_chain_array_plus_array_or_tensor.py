# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): an array
# plus a value that is an array or a tensor may be either, so it takes the array or the tensor arm.
import sys

import numpy as np
import tensorflow as tf


def kind(x):
    if isinstance(x, list):
        return tf.zeros([1])
    elif isinstance(x, np.ndarray):
        return tf.zeros([2])
    elif tf.is_tensor(x):
        return tf.zeros([3])
    return x


def pick():
    if len(sys.argv) > 5:
        return np.array([1.0, 2.0])
    return tf.constant([1.0, 2.0], tf.float64)


def consume(v):
    assert v.shape in ((2,), (3,))


consume(kind(np.array([1.0, 2.0]) + pick()))
