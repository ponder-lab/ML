# A shape list that an object stores may be appended to by the object's methods (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


class Grower:
    def __init__(self, shape):
        self.shape = shape

    def grow(self):
        self.shape.append(1)


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    grower = Grower(s)
    grower.grow()
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 1)
