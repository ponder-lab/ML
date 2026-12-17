# A shape built by appending a tensor in a loop over a range has a dimension of a size the analysis
# does not compute at each position (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    size = tf.constant(2)
    s = []
    for _ in range(2):
        s.append(size)
    x = tf.reshape(tf.ones([4]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (2, 2)
