# A loop over a range whose bound is a quotient is counted by the quotient's value (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    k = 4
    s = []
    for _ in range(k // 2):
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1)
