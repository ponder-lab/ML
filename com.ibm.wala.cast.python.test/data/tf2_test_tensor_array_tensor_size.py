# A `tf.TensorArray` whose size is a tensor stacks to a dynamic size, since TensorFlow's static shape does not know it (wala/ML#1035).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


array = tf.TensorArray(
    dtype=tf.int32,
    size=tf.reduce_sum(tf.ones([3], tf.int32)),
    element_shape=tf.TensorShape([]),
)
array = array.write(0, tf.constant(1))
consume(array.stack())
