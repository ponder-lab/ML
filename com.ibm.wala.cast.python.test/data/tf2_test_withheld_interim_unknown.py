# Test https://github.com/wala/ML/issues/680: a `np.array` of a value a loop feeds back, read before
# the loop's values reach it, leaves no member of unknown shape when the engine withholds it.
import numpy as np
import tensorflow as tf


def consume_looped(x):
    assert x.shape == (3, 3)
    assert x.dtype == tf.float32


def consume_once(x):
    assert x.shape == (3, 3)
    assert x.dtype == tf.float32


def to_numpy(data):
    if isinstance(data, list):
        data = np.array(data)
    return data


def looped():
    w = tf.ones([3, 3])
    m = tf.ones([3, 3])
    for _ in range(2):
        m = tf.matmul(to_numpy(m), w)
        consume_looped(m)


def once():
    w = tf.ones([3, 3])
    consume_once(tf.matmul(to_numpy(tf.ones([3, 3])), w))


looped()
once()
