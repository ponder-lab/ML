# Test https://github.com/wala/ML/issues/1535: a subscript of what `tf.nest.map_structure` returns
# over a list reads the function's result for an element of the list, not a row of it.
import tensorflow as tf


def consume(x):
    assert x.shape == (2, 3) and x.dtype == tf.float32


consume(tf.nest.map_structure(lambda t: t * 2.0, [tf.ones((2, 3)), tf.ones((4, 3))])[0])
