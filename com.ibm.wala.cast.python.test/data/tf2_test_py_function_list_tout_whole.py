# The result of a `tf.py_function` with a list `Tout` is a list, so a function given it whole receives no tensor (wala/ML#1436).
import tensorflow as tf


def consume(result):
    assert isinstance(result, list) and len(result) == 2


def pair(s):
    return [len(s.numpy())], [float(len(s.numpy()))]


consume(tf.py_function(pair, [tf.constant("ab")], [tf.int32, tf.float32]))
