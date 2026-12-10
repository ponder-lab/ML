# A `tf` re-exported through a module that itself imports it from another (wala/ML#1456).
from pkg.relay import tf


def consume(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


consume(tf.constant([1, 2], tf.int32))
