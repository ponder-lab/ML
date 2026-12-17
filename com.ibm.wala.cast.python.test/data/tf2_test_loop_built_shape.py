# A shape built from `[]` by appending in a loop over a range and extending it with a display
# has a known length and known elements (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    s.extend([3, 4])
    x = tf.reshape(tf.ones([12]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 3, 4)
