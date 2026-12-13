# Test: a script whose file name contains the framework's name. Its helper is program code, called
# from two sites, and it calls a framework function (wala/ML#1476).
import tensorflow as tf


def scale(k):
    return tf.ones((2, 3)) * k


a = scale(2.0)
b = scale(3.0)
assert a.shape == (2, 3) and b.shape == (2, 3)
