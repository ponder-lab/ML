# Test a chain of type tests on one value whose last path returns the value (wala/ML#1053), with the
# tensor test first: an array the program's arithmetic makes from an array and a number is no
# tensor, so it takes the array arm alone.
import numpy as np
import tensorflow as tf


def kind(x):
    if tf.is_tensor(x):
        return tf.zeros([3])
    elif isinstance(x, np.ndarray):
        return tf.zeros([2])
    return x


def consume(v):
    assert v.shape == (2,)


consume(kind(np.array([[0, 1], [1, 0]]) + 1))
