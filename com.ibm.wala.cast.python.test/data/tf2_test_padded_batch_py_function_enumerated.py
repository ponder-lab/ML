# A component of an enumerated `padded_batch` after a `tf.py_function` map has the rank its `padded_shapes` entry declares (wala/ML#1467).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (2, 2)


def encode(s, t):
    return [1, 2], [3, 4]


dataset = tf.data.Dataset.from_tensor_slices(([1, 2], [3, 4]))
dataset = dataset.map(lambda s, t: tf.py_function(encode, [s, t], [tf.int32, tf.int32]))
for i, (x, y) in enumerate(dataset.padded_batch(2, padded_shapes=((-1,), (-1,)))):
    consume(x)
