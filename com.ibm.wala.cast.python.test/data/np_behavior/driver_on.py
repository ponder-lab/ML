# Test https://github.com/wala/ML/issues/1533: a script that enables NumPy behavior runs its own functions with it.
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config

np_config.enable_numpy_behavior()


def f_on():
    assert hasattr(tf.ones(()), "astype")


f_on()
