# Test https://github.com/wala/ML/issues/1533: importing a submodule runs its package's initializer, which enables NumPy
# behavior.
import tensorflow as tf

import np_pkg.mod


def k():
    assert hasattr(tf.ones(()), "astype")


k()
