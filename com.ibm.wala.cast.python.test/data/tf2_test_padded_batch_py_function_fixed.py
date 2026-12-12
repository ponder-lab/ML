# A fixed `padded_shapes` entry after a `tf.py_function` map gives its component that extent (wala/ML#1467).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (2, 4)


def encode(s, t):
    return [1, 2], [3, 4]


dataset = tf.data.Dataset.from_tensor_slices(([1, 2], [3, 4]))
dataset = dataset.map(lambda s, t: tf.py_function(encode, [s, t], [tf.int32, tf.int32]))
for x, y in dataset.padded_batch(2, padded_shapes=((4,), (-1,))):
    consume(x)
