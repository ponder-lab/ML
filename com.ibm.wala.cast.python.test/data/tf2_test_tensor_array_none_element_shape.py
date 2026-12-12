# A `tf.TensorArray` built with an explicit `element_shape=None` stacks to an unknown shape, as one built without it does (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


array = tf.TensorArray(dtype=tf.int32, size=3, element_shape=None)
array = array.write(0, tf.constant(1))
consume(array.stack())
