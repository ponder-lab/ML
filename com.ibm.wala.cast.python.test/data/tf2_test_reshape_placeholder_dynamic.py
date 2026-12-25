# Test https://github.com/wala/ML/issues/1563: a reshape's `-1` placeholder over an input with a
# dynamic axis is dynamic, as TensorFlow's static shape reports `None` there, and over an input
# whose unknown axes are fixed sizes the analysis can't compute, it is unresolved.
import os

import tensorflow as tf


def consume_flat(x):
    assert x.shape == (None,)
    assert x.dtype == tf.float32


def consume_pair(x):
    assert x.shape == (None, 2)
    assert x.dtype == tf.float32


def consume_keyword(x):
    assert x.shape == (2, None)
    assert x.dtype == tf.float32


def consume_unresolved(x):
    assert x.shape == (8,)
    assert x.dtype == tf.float32


def f(t):
    consume_flat(tf.reshape(t, [-1]))
    consume_pair(tf.reshape(t, [-1, 2]))
    consume_keyword(tf.reshape(tensor=t, shape=[2, -1]))


f(tf.keras.Input((4,)))
n = int(os.environ.get("ROWS", "2"))
consume_unresolved(tf.reshape(tf.ones([n, 4]), [-1]))
