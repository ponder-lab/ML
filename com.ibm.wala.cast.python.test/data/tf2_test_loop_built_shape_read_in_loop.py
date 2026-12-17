# A shape read inside the loop that appends to it has each iteration's length, not the last
# (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(3):
        s.append(1)
        x = tf.reshape(tf.ones([1]), s)
        consume(x)
        assert x.shape.rank == len(s)


reshaped()
