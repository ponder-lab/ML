# A module on the nested PYTHONPATH entry `x/src`, which Python imports for `glob` before the
# standard library's module.
import tensorflow as tf


def glob(pattern):
    return tf.ones([5])
