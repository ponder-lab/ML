# A `padded_batch` after a map returning a tuple of two `tf.py_function` results reads each component's `padded_shapes` entry at its position (wala/ML#1467).
import tensorflow as tf


def consume(y):
    assert y.dtype == tf.int32 and y.shape == (2, 3)


def first(s):
    return tf.constant([1, 2])


def second(t):
    return tf.constant([3, 4])


dataset = tf.data.Dataset.from_tensor_slices(([1, 2], [3, 4]))
dataset = dataset.map(
    lambda s, t: (
        tf.py_function(first, [s], tf.int32),
        tf.py_function(second, [t], tf.int32),
    )
)
for x, y in dataset.padded_batch(2, padded_shapes=((-1,), (3,))):
    consume(y)
