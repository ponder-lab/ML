# A `tf.TensorArray` of a literal size and a declared element shape stacks to that size by that shape (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


array = tf.TensorArray(dtype=tf.int32, size=3, element_shape=tf.TensorShape([]))
array = array.write(0, tf.constant(1))
consume(array.stack())
