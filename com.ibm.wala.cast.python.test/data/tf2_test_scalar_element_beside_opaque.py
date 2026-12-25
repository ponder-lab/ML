# Test an operation on a rank-0 element of an array beside an operand the analysis can't read.
import numpy as np
import tensorflow as tf


def consume_left(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_right(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_tensor(x):
    assert x.dtype == tf.int64
    assert x.shape == ()


def f(array, r):
    for element in array:
        consume_left(element - r.start)
        consume_right(r.start + element)
        break


a = np.random.random_sample([2048]) * 240
a = a.astype(np.int64)
f(a, range(0, 300))
consume_tensor(tf.constant(3, tf.int64) - range(1, 300).start)
