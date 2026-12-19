# Test a type test of what a summary that returns its argument returns (wala/ML#1526): an op whose
# summary returns its array argument makes a tensor of it, which takes the tensor arm.
import numpy as np
import tensorflow as tf


def kind(x):
    if isinstance(x, np.ndarray):
        return tf.zeros([2])
    elif tf.is_tensor(x):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (3,)


consume(kind(tf.math.lgamma(np.array([1.0, 2.0]))))
