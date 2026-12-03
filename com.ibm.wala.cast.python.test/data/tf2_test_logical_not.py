# Test `tf.math.logical_not`, a `bool` tensor of its input's shape (wala/ML#1374), and a masked
# loss built from it, whose per-sequence sum keeps its rank.
import json

import tensorflow as tf


def consume_vector(x):
    assert x.shape == (2,) and x.dtype == tf.bool
    return x


def consume_mask(x):
    assert x.shape == (4, 7) and x.dtype == tf.bool
    return x


def consume_sequence_loss(x):
    assert x.shape == (4,) and x.dtype == tf.float32
    return x


def consume_unknown(x):
    assert x.shape == (2, 3) and x.dtype == tf.bool
    return x


consume_vector(tf.math.logical_not(tf.constant([True, False])))

real = tf.ones((4, 7), dtype=tf.int32)
mask = tf.logical_not(tf.math.equal(real, 0))
consume_mask(mask)
loss_ = tf.ones((4, 7))
mask = tf.cast(mask, dtype=loss_.dtype)
loss_ *= mask
loss_ = tf.reduce_sum(loss_, axis=1)
consume_sequence_loss(loss_ / tf.reduce_sum(mask, axis=1))

consume_unknown(tf.math.logical_not(tf.ones(json.loads("[2, 3]")) > 0))
