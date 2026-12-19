# Test https://github.com/wala/ML/issues/1533: importing a submodule from its package runs the package's initializer, which
# enables NumPy behavior.
import tensorflow as tf

from np_pkg import mod


def k():
    assert hasattr(tf.ones(()), "astype")


k()
