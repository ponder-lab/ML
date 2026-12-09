# A `tf.py_function` whose `Tout` the analysis does not resolve still returns a tensor (wala/ML#1436).
import tensorflow as tf


def consume(z):
    assert z.dtype == tf.int32


def one(s):
    return [len(s.numpy())]


consume(tf.py_function(one, [tf.constant("ab")], tf.as_dtype("int32")))
