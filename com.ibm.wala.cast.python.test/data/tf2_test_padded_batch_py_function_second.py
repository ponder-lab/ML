# The second component of a `padded_batch` after a `tf.py_function` map takes the second `padded_shapes` entry (wala/ML#1467).
import tensorflow as tf


def consume(y):
    assert y.dtype == tf.int32 and y.shape == (2, 3)


def encode(s, t):
    return [1, 2], [3, 4]


dataset = tf.data.Dataset.from_tensor_slices(([1, 2], [3, 4]))
dataset = dataset.map(lambda s, t: tf.py_function(encode, [s, t], [tf.int32, tf.int32]))
for x, y in dataset.padded_batch(2, padded_shapes=((-1,), (3,))):
    consume(y)
