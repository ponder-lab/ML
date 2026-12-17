# A loop over a range whose bound is negative appends nothing (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(1 - 2):
        s.append(1)
    s.extend([3, 4])
    x = tf.reshape(tf.ones([12]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (3, 4)
