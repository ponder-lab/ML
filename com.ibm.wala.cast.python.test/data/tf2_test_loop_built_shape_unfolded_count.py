# A loop over a range whose bound the analysis cannot compute is not counted, so its read declines
# (wala/ML#1245).
import random

import tensorflow as tf


def consume(t):
    pass


def reshaped(n):
    s = []
    for _ in range(n):
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped(random.randint(2, 2))
consume(x)
assert x.shape == (1, 1)
