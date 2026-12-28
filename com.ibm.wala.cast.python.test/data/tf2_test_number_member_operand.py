# Test https://github.com/wala/ML/issues/1570: a Python number member of an elementwise operation's
# left operand converts to the dtype of the operand beside it, so an accumulator that starts at a
# Python number and then holds an array or a tensor reads the dtype of what it accumulates.
import numpy as np
import tensorflow as tf


def consume_array_sum(x):
    assert isinstance(x, int) or (x.shape == () and x.dtype == np.int64)


def consume_array_difference(x):
    assert x.shape == ()
    assert x.dtype == np.int64


def consume_tensor_sum(x):
    assert isinstance(x, int) or (x.shape == (3,) and x.dtype == tf.float32)


def consume_float_sum(x):
    assert isinstance(x, float) or (x.shape == (3,) and x.dtype == tf.float32)


def array_sum(array, h):
    acc = 0
    for e in array:
        acc = acc + e
    consume_array_sum(acc)
    consume_array_difference(acc - h)


def tensor_sum(tensors):
    acc = 0
    for t in tensors:
        acc = acc + t
    consume_tensor_sum(acc)


def float_sum(tensors):
    acc = 0.0
    for t in tensors:
        acc = acc + t
    consume_float_sum(acc)


array_sum((np.random.random_sample([4]) * 240).astype(np.int64), 3)
tensor_sum([tf.ones(3), tf.ones(3)])
float_sum([tf.ones(3), tf.ones(3)])
