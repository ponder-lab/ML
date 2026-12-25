# Test https://github.com/wala/ML/issues/1560: `tf.reduce_any` raises an `InvalidArgumentError` on
# an `int32` input, passed by position, so `consume` never receives a tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(tf.reduce_any(tf.constant([1, 0])))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
