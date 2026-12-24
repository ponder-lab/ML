# Test https://github.com/wala/ML/issues/1554: `tf.keras.backend.mean` converts a `bool` input to
# `tf.keras.backend.floatx()`, which `set_floatx` makes statically unknown. At run time it is
# `float64`, and the analysis reads the unknown dtype.
import tensorflow as tf

K = tf.keras.backend

tf.keras.backend.set_floatx("float64")


def consume(x):
    assert x.shape == ()
    assert x.dtype == tf.float64


consume(K.mean(tf.constant([True, False])))
