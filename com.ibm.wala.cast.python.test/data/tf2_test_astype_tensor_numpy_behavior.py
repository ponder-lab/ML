# Test https://github.com/wala/ML/issues/1533: under NumPy behavior a tensor has `astype`, so a
# helper's `astype` converts both the array and the tensor its parameter holds.
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()


def consume(x):
    assert (tf.is_tensor(x) and tuple(x.shape) == (5, 5) and x.dtype == tf.float32) or (
        isinstance(x, np.ndarray) and x.shape == (5, 20) and x.dtype == np.float32
    )


def cast(x):
    return x.astype(np.float32)


consume(cast(np.random.randn(5, 20)))
consume(cast(tf.ones((5, 5), dtype=tf.float64)))
