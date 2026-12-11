# Iterating a starred tuple literal of known length yields every element (wala/ML#989).
import tensorflow as tf


def consume(x):
    assert x.dtype in (tf.float32, tf.int32)


pair = (tf.zeros((2,), tf.int32), tf.ones((3,)))
for x in (tf.ones((5,)), *pair):
    consume(x)
