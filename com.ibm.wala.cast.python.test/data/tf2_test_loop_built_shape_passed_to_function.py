# A shape list passed to a program function may be changed by it, so its read declines
# (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def grow(shape):
    shape.append(1)


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    grow(s)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 1)
