# Test https://github.com/wala/ML/issues/1562: a reduction with `keepdims=True` whose `axis` the
# analysis can't read keeps its input's rank, each axis either `1` or the input's size there.
import os

import tensorflow as tf


def consume_keep(t):
    assert t.shape == (1, 1)
    assert t.dtype == tf.float32


def consume_keep_keyword(t):
    assert t.shape == (2, 1)
    assert t.dtype == tf.float32


def consume_list(t):
    assert t.shape == (1, 1)
    assert t.dtype == tf.float32


def consume_list_no_keep(t):
    assert t.shape == ()
    assert t.dtype == tf.float32


def consume_dynamic(t):
    assert t.shape == (None, 1)
    assert t.dtype == tf.float32


def consume_global(t):
    assert t.shape == (2, 1)
    assert t.dtype == tf.float32


def f(t, a):
    consume_dynamic(tf.reduce_sum(t, a, keepdims=True))


def g(t):
    consume_global(tf.reduce_sum(t, axis, keepdims=True))


axis = int(os.environ.get("REDUCE_AXIS", "1"))
consume_keep(tf.reduce_sum(tf.ones((1, 3)), axis, True))
consume_keep_keyword(
    tf.reduce_mean(input_tensor=tf.ones((2, 3)), axis=axis, keepdims=True)
)
consume_list(tf.reduce_sum(tf.ones((2, 3)), [0, axis], keepdims=True))
consume_list_no_keep(tf.reduce_sum(tf.ones((2, 3)), [0, axis]))
f(tf.keras.Input((4,)), axis)
g(tf.ones((2, 3)))
