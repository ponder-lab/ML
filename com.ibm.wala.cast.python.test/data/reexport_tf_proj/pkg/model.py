# A module that imports `tensorflow`, through which `tf2_test_reexport_tf.py` imports it (wala/ML#1456).
import tensorflow as tf


def helper():
    return 1
