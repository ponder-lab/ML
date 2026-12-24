# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.std` raises a `TypeError` on an
# integer input, so `consume` never receives a tensor.
import tensorflow as tf

K = tf.keras.backend


def consume(x):
    assert False, "Unreachable."


try:
    consume(K.std(tf.constant([1, 2])))
except TypeError:
    pass
else:
    raise AssertionError("Expected a TypeError.")
