# Test https://github.com/wala/ML/issues/1535: a `tf.nest.map_structure` call over a tensor returns
# the function's result, so its element is a row of that result.
import tensorflow as tf


def consume(x):
    assert x.shape == (3,) and x.dtype == tf.float32


consume(tf.nest.map_structure(lambda t: t * 2.0, tf.ones((2, 3)))[0])
