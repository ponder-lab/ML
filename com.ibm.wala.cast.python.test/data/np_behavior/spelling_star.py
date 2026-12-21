# Test https://github.com/wala/ML/issues/1533: NumPy behavior enabled through the function a star
# import binds, which the module reads as a global.
import tensorflow as tf
from tensorflow.python.ops.numpy_ops.np_config import *

enable_numpy_behavior()


def s():
    assert hasattr(tf.ones(()), "astype")


s()
