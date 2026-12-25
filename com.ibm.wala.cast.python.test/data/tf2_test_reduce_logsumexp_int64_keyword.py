# Test https://github.com/wala/ML/issues/1559: `tf.math.reduce_logsumexp` raises an
# `InvalidArgumentError` on an `int64` input, passed by keyword, so `consume` never receives a
# tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(
        tf.math.reduce_logsumexp(input_tensor=tf.ones([2, 3], dtype=tf.int64), axis=1)
    )
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
