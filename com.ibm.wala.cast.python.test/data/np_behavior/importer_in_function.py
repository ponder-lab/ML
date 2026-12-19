# Test https://github.com/wala/ML/issues/1533: an import inside a function enables NumPy behavior when the function runs.
import tensorflow as tf


def load():
    import shared_enabler


def m():
    assert hasattr(tf.ones(()), "astype")


load()
m()
