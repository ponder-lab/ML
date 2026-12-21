# Test https://github.com/wala/ML/issues/1533: a script that imports a module with the built-in
# `__import__`, by a name computed at run time, and calls its function enabling NumPy behavior runs
# with it.
import tensorflow as tf

__import__("dyn_" + "enabler_fn").turn_on()


def b():
    assert hasattr(tf.ones(()), "astype")


b()
