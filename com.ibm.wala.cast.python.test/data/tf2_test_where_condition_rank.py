# Test https://github.com/wala/ML/issues/482: `tf.where`'s result is the broadcast of its condition
# and both values, so a condition of a higher rank widens it.
import json

import tensorflow as tf


def consume_mask(x):
    assert x.shape == (4, 5)
    assert x.dtype == tf.int32


def consume_cast_mask(x):
    assert x.shape == (4, 5)
    assert x.dtype == tf.int32


def consume_row(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


def consume_values(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


def consume_list_values(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_list_row(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.int32


def consume_unknown(x):
    assert x.shape == (2, 3)
    assert x.dtype == tf.float32


logits = tf.ones((4, 5, 6))
mask = tf.argmax(logits, -1) != 2
consume_mask(tf.where(mask, 1, 0))
consume_cast_mask(tf.cast(tf.where(mask, 1, 0), tf.int32))
consume_row(tf.where(tf.ones((2, 3)) > 0, tf.ones((3,)), 0.0))
consume_values(tf.where(tf.ones((3,)) > 0, tf.ones((2, 3)), tf.zeros((2, 3))))
consume_unknown(tf.where(tf.ones(json.loads("[2, 3]")) > 0, 1.0, 0.0))

# List literals, which TensorFlow converts to tensors.
consume_list_values(tf.where(tf.constant(True), [1, 2, 3], [4, 5, 6]))
consume_list_row(tf.where(tf.ones((2, 3)) > 0, [[1, 2, 3]], 0))
