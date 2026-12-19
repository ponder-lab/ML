# Test https://github.com/wala/ML/issues/1418: `@` of an array and a tensor converts the array to the tensor's dtype, as NumPy defers to the tensor.
import numpy as np
import tensorflow as tf


def consume(x):
    assert tuple(x.shape) == (2, 4)
    assert x.dtype == tf.float32


consume(np.ones((2, 3)) @ tf.ones((3, 4)))
