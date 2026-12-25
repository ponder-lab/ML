# Test https://github.com/wala/ML/issues/1560: `tf.math.reduce_any` raises an `InvalidArgumentError`
# on a `float32` input, passed by position with `axis` by keyword, so `consume` never receives a
# tensor.
import tensorflow as tf


def consume(x):
    assert False, "Unreachable."


try:
    consume(tf.math.reduce_any(tf.ones([2, 3]), axis=0))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
