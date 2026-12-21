# Test https://github.com/wala/ML/issues/1533: NumPy behavior enabled through its public export.
import tensorflow as tf

tf.experimental.numpy.experimental_enable_numpy_behavior()


def s():
    assert hasattr(tf.ones(()), "astype")


s()
