# Test https://github.com/wala/ML/issues/1533: importing a module that enables NumPy behavior enables it.
import tensorflow as tf

import shared_enabler


def g():
    assert hasattr(tf.ones(()), "astype")


g()
