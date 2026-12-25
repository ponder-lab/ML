# Test https://github.com/wala/ML/issues/1559: `tf.reduce_logsumexp` raises an
# `InvalidArgumentError` on a `complex128` input, so `consume` never receives a tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(tf.reduce_logsumexp(tf.ones([2, 3], dtype=tf.complex128)))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
