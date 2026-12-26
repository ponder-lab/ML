# Test an operation on a rank-0 element of an array beside an operand the analysis can't read.
import os

import numpy as np
import tensorflow as tf


class Holder:
    pass


# An attribute set under a name the analysis can't read, so a read of it is an operand the analysis
# can't read either.
holder = Holder()
setattr(holder, os.environ.get("HOLDER_ATTRIBUTE", "start"), 0)


def consume_left(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_right(x):
    assert x.dtype == np.int64
    assert np.shape(x) == ()


def consume_tensor(x):
    assert x.dtype == tf.int64
    assert x.shape == ()


def f(array, h):
    for element in array:
        consume_left(element - h.start)
        consume_right(h.start + element)
        break


a = np.random.random_sample([2048]) * 240
a = a.astype(np.int64)
f(a, holder)
consume_tensor(tf.constant(3, tf.int64) - holder.start)
