# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053): an
# element of a vector, which is a NumPy scalar and no array, takes the path past the chain.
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
    assert v.shape == () and v.dtype == np.int64


consume(kind(np.array([1, 2])[0]))
