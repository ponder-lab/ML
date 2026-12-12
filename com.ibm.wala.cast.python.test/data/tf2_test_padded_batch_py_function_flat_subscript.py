# A flat `padded_shapes` after a single-result `tf.py_function` map is the shape of the element as a whole, so a constant subscript of a batch reads one padded element (wala/ML#1467).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (4,)


def encode(s):
    return tf.constant([1, 2])


dataset = tf.data.Dataset.from_tensor_slices([1, 2])
dataset = dataset.map(lambda s: tf.py_function(encode, [s], tf.int32))
for x in dataset.padded_batch(2, padded_shapes=(4,)):
    consume(x[0])
