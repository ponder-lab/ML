# A loop over a range with a start is not counted by its first argument (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(1, 3):
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1)
