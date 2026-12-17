# A shape appended to in two loops on two branches has runs in no fixed order, so its read declines
# (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped(flag):
    s = []
    if flag:
        for _ in range(2):
            s.append(1)
    else:
        for _ in range(3):
            s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped(True)
consume(x)
assert x.shape == (1, 1)
