# A loop over a range whose bound is a sum is counted (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    k = 1
    s = []
    for _ in range(k + 1):
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1)
