# A shape list that an object stores and appends another value to holds an element its counted runs
# do not, so it is not read (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


class Grower:
    def __init__(self, shape):
        self.shape = shape

    def grow(self):
        self.shape.append(7)


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    grower = Grower(s)
    grower.grow()
    x = tf.reshape(tf.ones([7]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 7)
