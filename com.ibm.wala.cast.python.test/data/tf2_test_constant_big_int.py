# A tensor of a Python int too large for int32, which TensorFlow makes int64 (wala/ML#1459).
import tensorflow as tf


def consume(x):
    assert x.dtype == tf.int64
    assert x.shape == ()


consume(tf.constant(1099511627776))
