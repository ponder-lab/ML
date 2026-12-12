# A `padded_batch` after a one-entry list-`Tout` `tf.py_function` map pads its one component to its `padded_shapes` entry (wala/ML#1467).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (2, 2)


def encode(s):
    return [[1, 2]]


dataset = tf.data.Dataset.from_tensor_slices([1, 2])
dataset = dataset.map(lambda s: tf.py_function(encode, [s], [tf.int32]))
for (x,) in dataset.padded_batch(2, padded_shapes=((-1,),)):
    consume(x)
