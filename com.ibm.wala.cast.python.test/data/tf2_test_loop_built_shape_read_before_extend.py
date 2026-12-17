# A shape list read before it is extended is not read (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    empty = not s
    s.extend([3, 4])
    assert not empty
    x = tf.reshape(tf.ones([12]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 3, 4)
