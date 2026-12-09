# Two datasets mapping `tf.unstack` over elements of different shapes each unpack their own pieces (wala/ML#1437).
import tensorflow as tf


def consume_ints(a):
    assert a.shape == (3,) and a.dtype == tf.int32


def consume_floats(a):
    assert a.shape == (5,) and a.dtype == tf.float32


ints = tf.data.Dataset.from_tensor_slices(tf.zeros([4, 2, 3], tf.int32))
for a, b in ints.map(lambda x: tf.unstack(x)):
    consume_ints(a)
floats = tf.data.Dataset.from_tensor_slices(tf.zeros([4, 2, 5], tf.float32))
for a, b in floats.map(lambda x: tf.unstack(x)):
    consume_floats(a)
