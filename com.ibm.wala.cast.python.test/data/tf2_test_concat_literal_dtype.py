# Test https://github.com/wala/ML/issues/1362: a `tf.concat` converts a Python literal element to
# the dtype of the list's tensors, wherever the literal sits.
import tensorflow as tf


def consume_literal_first_int(x):
    assert x.shape == (4,)
    assert x.dtype == tf.int64


def consume_literal_first_float(x):
    assert x.shape == (4,)
    assert x.dtype == tf.float64


def consume_tensor_first(x):
    assert x.shape == (4,)
    assert x.dtype == tf.int64


def consume_literal_around(x):
    assert x.shape == (5,)
    assert x.dtype == tf.int64


def consume_literals_only(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_mixed(x):
    assert x.shape == (4,)
    assert x.dtype == tf.int64


def head(flag):
    return [2] if flag else tf.zeros((1,), dtype=tf.int64)


def consume_mapped(x):
    assert x.shape == (2, 5)
    assert x.dtype == tf.int64


consume_literal_first_int(tf.concat([[1], tf.zeros((3,), dtype=tf.int64)], axis=0))
consume_literal_first_float(
    tf.concat([[1.0], tf.zeros((3,), dtype=tf.float64)], axis=0)
)
consume_tensor_first(tf.concat([tf.zeros((3,), dtype=tf.int64), [2]], axis=0))
consume_literal_around(tf.concat([[1], tf.zeros((3,), dtype=tf.int64), [2]], axis=0))
consume_literals_only(tf.concat([[1], [2, 3]], axis=0))
for flag in [True, False]:
    consume_mixed(tf.concat([head(flag), tf.zeros((3,), dtype=tf.int64)], axis=0))

dataset = tf.data.Dataset.from_tensor_slices(tf.zeros((4, 3), dtype=tf.int64))
dataset = dataset.map(lambda s: tf.concat([[1], s, [2]], axis=0)).batch(2)
for batch in dataset:
    consume_mapped(batch)
