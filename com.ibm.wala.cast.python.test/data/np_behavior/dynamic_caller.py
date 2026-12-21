# Test https://github.com/wala/ML/issues/1533: a script that imports a module by a name computed at
# run time and calls its function enabling NumPy behavior runs with it.
import importlib

import tensorflow as tf

importlib.import_module("dyn_" + "enabler_fn").turn_on()


def e():
    assert hasattr(tf.ones(()), "astype")


e()
