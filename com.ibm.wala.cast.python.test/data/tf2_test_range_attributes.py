# Test https://github.com/wala/ML/issues/1566: the `start`, `stop` and `step` attributes of a
# `range` object are Python `int`s, with the values of the `range` call's arguments.
import numpy as np
import tensorflow as tf


def consume_start(x):
    assert x.shape == ()
    assert x.dtype == np.int64


def consume_stop(x):
    assert x.shape == ()
    assert x.dtype == np.int64


def consume_step(x):
    assert x.shape == ()
    assert x.dtype == np.int64


def consume_tensor_start(x):
    assert x.shape == ()
    assert x.dtype == tf.int64


def consume_default_start(x):
    assert x.shape == (0,)
    assert x.dtype == tf.float32


def consume_only_stop(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_default_step(x):
    assert x.shape == (1,)
    assert x.dtype == tf.float32


def consume_given_step(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_given_start(x):
    assert x.shape == (4,)
    assert x.dtype == tf.float32


def f(array, r):
    for element in array:
        consume_start(r.start + element)
        consume_stop(r.stop + element)
        consume_step(r.step + element)


def g(r):
    consume_default_start(tf.zeros([r.start]))
    consume_only_stop(tf.zeros([r.stop]))


def h(r):
    consume_default_step(tf.zeros([r.step]))


def k(r):
    consume_given_start(tf.zeros([r.start]))
    consume_given_step(tf.zeros([r.step]))


f(np.ones([4]).astype(np.int64), range(0, 300))
g(range(3))
h(range(0, 300))
k(range(4, 300, 2))
consume_tensor_start(tf.constant(3, tf.int64) - range(1, 300).start)
