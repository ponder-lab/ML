# A list allocated in the loop that appends to it is a new list each iteration (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    for _ in range(3):
        s = []
        s.append(1)
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1,)
