# Test https://github.com/wala/ML/issues/1557: `tf.keras.backend.sum` raises an `InvalidArgumentError` on a
# `bool` input, so `consume` never receives a tensor.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert False, "Unreachable."


try:
    consume(K.sum(tf.constant([[True, False]])))
except tf.errors.InvalidArgumentError:
    pass
else:
    raise AssertionError("Expected an InvalidArgumentError.")
