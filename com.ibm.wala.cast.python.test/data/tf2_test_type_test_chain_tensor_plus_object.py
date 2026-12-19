# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): a tensor
# plus an object whose class defines the reflected operator is what that operator returns, here a
# list, so it takes the list arm.
import numpy as np
import tensorflow as tf


class Wrapper:
    def __radd__(self, other):
        return [other]


def kind(x):
    if isinstance(x, list):
        return tf.zeros([1])
    elif isinstance(x, np.ndarray):
        return tf.zeros([2])
    elif tf.is_tensor(x):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (1,)


consume(kind(tf.constant([1.0, 2.0]) + Wrapper()))
