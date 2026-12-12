# A `tf.TensorArray`'s `gather` has the array's dtype and an unknown shape, which depends on the indices it gathers (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (2,)


array = tf.TensorArray(dtype=tf.int32, size=3, element_shape=tf.TensorShape([]))
array = array.write(0, tf.constant(1))
array = array.write(1, tf.constant(2))
consume(array.gather([0, 1]))
