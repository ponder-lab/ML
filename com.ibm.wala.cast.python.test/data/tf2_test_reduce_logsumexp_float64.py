# Test https://github.com/wala/ML/issues/1559: `tf.reduce_logsumexp` keeps a `float64` input's
# dtype.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.float64
    assert x.shape == (2,)


consume(tf.reduce_logsumexp(tf.ones([2, 3], dtype=tf.float64), 1))
