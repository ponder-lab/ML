# Test a type test of what a summary that returns its argument returns (wala/ML#1526): an array no
# such summary returns takes the array arm alone.
import numpy as np
import tensorflow as tf


def kind(x):
    if isinstance(x, np.ndarray):
        return tf.zeros([2])
    elif tf.is_tensor(x):
        return tf.zeros([3])
    return x


def consume(v):
    assert v.shape == (2,)


consume(kind(np.array([1.0, 2.0])))
