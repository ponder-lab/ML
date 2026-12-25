# Test https://github.com/wala/ML/issues/1560: `tf.reduce_all` of a comparison's `bool` result
# reduces it along `axis`.
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.bool
    assert x.shape == (3,)


consume(tf.reduce_all(tf.ones([2, 3]) > 0, axis=0))
