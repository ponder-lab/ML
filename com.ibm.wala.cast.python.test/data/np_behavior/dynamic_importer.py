# Test https://github.com/wala/ML/issues/1533: a module imported by a name computed at run time may enable NumPy behavior.
import importlib

import tensorflow as tf

importlib.import_module("shared_" + "enabler")


def d():
    assert hasattr(tf.ones(()), "astype")


d()
