# The values of a dictionary unpacked into names: each name may be any value, since the order of the keys is not modeled (wala/ML#1431).
import tensorflow as tf


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


first, second = {"x": tf.ones((2,)), "y": tf.zeros((3,), tf.int32)}.values()
consume(second)
