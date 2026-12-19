# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): a value
# that is an array or a tensor takes the array or the tensor arm, and no path past the chain.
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
        return np.array([[0, 1], [1, 0]])
    return tf.constant([[0, 1], [1, 0]])


def consume(v):
    assert v.shape in ((2,), (3,))


consume(kind(pick()))
