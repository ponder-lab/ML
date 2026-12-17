# A loop that may break appends fewer times than its range (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for i in range(3):
        s.append(1)
        if i == 1:
            break
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1)
