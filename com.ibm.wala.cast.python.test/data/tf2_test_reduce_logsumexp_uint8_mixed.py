# Test https://github.com/wala/ML/issues/1559: `tf.reduce_logsumexp` raises an
# `InvalidArgumentError` on a `uint8` input, passed by position with `axis` by keyword, so `consume`
# never receives a tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(tf.reduce_logsumexp(tf.ones([2, 3], dtype=tf.uint8), axis=0))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
