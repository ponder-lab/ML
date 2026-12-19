# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): an array
# plus a tensor, which is a tensor, takes the tensor arm.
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


def consume(v):
    assert v.shape == (3,)


consume(kind(np.array([1.0, 2.0]) + tf.constant([1.0, 2.0], tf.float64)))
