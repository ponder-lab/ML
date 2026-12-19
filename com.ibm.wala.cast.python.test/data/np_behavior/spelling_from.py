# Test https://github.com/wala/ML/issues/1533: NumPy behavior enabled through the function imported by name.
import tensorflow as tf
from tensorflow.python.ops.numpy_ops.np_config import enable_numpy_behavior

enable_numpy_behavior()


def s():
    assert hasattr(tf.ones(()), "astype")


s()
