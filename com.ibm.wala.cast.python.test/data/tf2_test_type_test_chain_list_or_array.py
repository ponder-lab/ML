# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): a value
# that is a list or an array takes the list or the array arm, and no path past the chain.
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
        return [[0, 1], [1, 0]]
    return np.array([[0, 1], [1, 0]])


def consume(v):
    assert v.shape in ((1,), (2,))


consume(kind(pick()))
