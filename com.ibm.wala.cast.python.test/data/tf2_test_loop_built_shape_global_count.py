# A loop over a range whose bound is a global is counted by the global's value (wala/ML#1245).
import tensorflow as tf

COUNT = 2


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(COUNT):
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1)
