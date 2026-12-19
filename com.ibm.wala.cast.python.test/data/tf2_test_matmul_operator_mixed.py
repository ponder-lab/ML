# Test https://github.com/wala/ML/issues/1418: `@` of a tensor and an array converts the array to the tensor's dtype.
import numpy as np
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == tf.float32


consume(tf.ones((2, 3)) @ np.ones((3, 4)))
