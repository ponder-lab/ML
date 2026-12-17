# A shape built by appending a parameter in a loop over a range reads the parameter's value at each
# position (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped(size):
    s = []
    for _ in range(2):
        s.append(size)
    x = tf.reshape(tf.ones([9]), s)
    return x


x = reshaped(3)
consume(x)
assert x.shape == (3, 3)
