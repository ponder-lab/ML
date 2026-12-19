# Test a chain whose earlier type test is negated (wala/ML#1053): a value that is a list or a tensor
# reaches the later tensor test only as the list, so the tensor test's arm is dead.
import sys

import tensorflow as tf


def kind(x):
    if not isinstance(x, list):
        return tf.zeros([3])
    if tf.is_tensor(x):
        return tf.zeros([1])
    return tf.zeros([2])


def pick():
    if len(sys.argv) > 5:
        return [1.0, 2.0]
    return tf.ones([2])


def consume(v):
    assert v.shape in ((2,), (3,))


consume(kind(pick()))
