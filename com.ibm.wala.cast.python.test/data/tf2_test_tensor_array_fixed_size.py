# A `tf.TensorArray` of a literal size built with an explicit `dynamic_size=False` stacks to that size (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


array = tf.TensorArray(
    dtype=tf.int32, size=3, dynamic_size=False, element_shape=tf.TensorShape([])
)
array = array.write(0, tf.constant(1))
consume(array.stack())
