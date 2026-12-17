# A program that deletes an element by subscript from a list the analysis does not see may change
# any list, so a shape built in a loop is not read (wala/ML#1245).
import random

import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    x = tf.reshape(tf.ones((1,)), s)
    return x


values = random.sample([1, 2], 2)
del values[0]
assert len(values) == 1
x = reshaped()
consume(x)
assert x.shape == (1, 1)
