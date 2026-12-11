# A starred tuple literal of known length gives the display exact positions (wala/ML#989).
import tensorflow as tf


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


pair = (tf.zeros((2,), tf.int32), tf.ones((3,)))
leading = (tf.ones((5,)), *pair)
consume(leading[1])
