# A `tf.TensorArray` whose size is a Python `int` of a value the analysis does not read stacks to an unresolved size (wala/ML#1035).
import json

import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int32 and x.shape == (3,)


array = tf.TensorArray(
    dtype=tf.int32, size=json.loads("3"), element_shape=tf.TensorShape([])
)
array = array.write(0, tf.constant(1))
consume(array.stack())
