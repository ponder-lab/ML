# A module whose file name is the name of the namespace package `utils`, and of the regular package
# `regular` below, but which no import in this project reaches.
import tensorflow as tf


def make():
    return tf.ones([3])
