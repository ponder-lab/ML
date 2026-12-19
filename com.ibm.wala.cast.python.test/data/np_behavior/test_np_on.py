# Test https://github.com/wala/ML/issues/1533: a test module that enables NumPy behavior when pytest collects it.
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()


def test_on():
    assert hasattr(tf.ones(()), "astype")
