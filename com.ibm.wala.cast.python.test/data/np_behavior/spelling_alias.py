# Test https://github.com/wala/ML/issues/1533: NumPy behavior enabled through the conventional alias of TensorFlow's NumPy
# module.
import tensorflow as tf
import tensorflow.experimental.numpy as tnp

tnp.experimental_enable_numpy_behavior()


def s():
    assert hasattr(tf.ones(()), "astype")


s()
