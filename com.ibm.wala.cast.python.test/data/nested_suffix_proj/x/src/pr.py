# A module on the nested PYTHONPATH entry `x/src`, which Python imports for `pr` before the
# namespace package `pr/` at the root.
import tensorflow as tf


def make():
    return tf.ones([2, 2])
