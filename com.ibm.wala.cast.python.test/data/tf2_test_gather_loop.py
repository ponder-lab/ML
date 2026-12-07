# Test https://github.com/wala/ML/issues/1421: a `tf.gather` whose operand a loop feeds back reads
# the shape the loop's values have, as the same gather outside a loop does.
import numpy as np
import tensorflow as tf


def consume_looped(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def consume_once(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def to_numpy(data):
    if isinstance(data, list):
        data = np.array(data)
    return data


def looped():
    y = tf.ones([3])
    for _ in range(2):
        y = tf.gather(to_numpy(y), tf.constant([0, 1, 2]))
        consume_looped(y)


def once():
    y = tf.ones([3])
    y = tf.gather(to_numpy(y), tf.constant([0, 1, 2]))
    consume_once(y)


looped()
once()
