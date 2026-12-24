# Test https://github.com/wala/ML/issues/1557: `tf.reduce_logsumexp` raises an `InvalidArgumentError` on a
# `bool` input, so `consume` never receives a tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(tf.reduce_logsumexp(tf.constant([[True, False]])))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
