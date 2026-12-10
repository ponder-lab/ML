# A `tf.constant` called through a `tf` the program imports from its own module is a tensor (wala/ML#1456).
from pkg.model import tf


def consume(x):
    assert x.dtype == tf.int32


consume(tf.constant([1, 2], tf.int32))
