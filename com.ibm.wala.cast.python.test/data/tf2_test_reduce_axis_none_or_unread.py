# Test https://github.com/wala/ML/issues/1569: a reduction whose `axis` may be `None` or a Python
# number the analysis can't read reads both the reduction over every axis and the reduction over an
# axis it can't read.
import os

import tensorflow as tf


def consume_positional(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_keyword(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_all_keywords(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_reduced(x):
    assert x.shape in ((), (2,))
    assert x.dtype == tf.float32


def consume_argmax(x):
    assert x.shape in ((3,), (2,))
    assert x.dtype == tf.int64


def axis():
    if os.environ.get("REDUCE_NONE"):
        return None
    return int(os.environ.get("REDUCE_AXIS", "1"))


t = tf.ones((2, 3))
consume_positional(tf.reduce_sum(t, axis(), keepdims=True))
consume_keyword(tf.reduce_max(t, axis=axis(), keepdims=True))
consume_all_keywords(tf.reduce_mean(input_tensor=t, axis=axis(), keepdims=True))
consume_reduced(tf.reduce_sum(t, axis()))
consume_argmax(tf.math.argmax(t, axis()))
