# Test https://github.com/wala/ML/issues/983: under NumPy behavior a tensor's `astype` returns a
# tensor, so its result reads the TensorFlow origin, while an array's stays NumPy.
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()


def consume(x):
    pass


t = tf.ones((2, 3)).astype(tf.int32)
assert isinstance(t, tf.Tensor) and t.shape == (2, 3) and t.dtype == tf.int32
consume(t)

a = np.ones((2, 3)).astype(np.int32)
assert isinstance(a, np.ndarray) and a.shape == (2, 3) and a.dtype == np.int32
consume(a)
