# A `tf.TensorArray` with a declared element shape reads an element by that shape (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (2,)


array = tf.TensorArray(dtype=tf.int32, size=3, element_shape=tf.TensorShape([2]))
array = array.write(0, tf.constant([1, 2]))
consume(array.read(0))
