# A portion of the namespace package `pr`, which `x/src/pr.py` takes precedence over.
import tensorflow as tf


def make():
    return tf.ones([3])
