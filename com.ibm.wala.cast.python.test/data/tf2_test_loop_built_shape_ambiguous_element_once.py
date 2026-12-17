# A shape built by appending, once, a value that may be either of two sizes reads one shape per
# size (wala/ML#1245).
import random

import tensorflow as tf


def consume(t):
    pass


def reshaped():
    size = 2 if random.random() < 2 else 3
    s = []
    for _ in range(1):
        s.append(size)
    x = tf.reshape(tf.ones([size]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (2,)
