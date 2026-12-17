# A shape built by appending, twice, a value that may be either of two sizes may hold either at each
# position as far as the read can tell, so it declines (wala/ML#1245).
import random

import tensorflow as tf


def consume(t):
    pass


def reshaped():
    size = 2 if random.random() < 2 else 3
    s = []
    for _ in range(2):
        s.append(size)
    x = tf.reshape(tf.ones([size * size]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (2, 2)
