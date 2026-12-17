# A loop over a range and an extension that together pass the read's bound on a shape's length are
# not read (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(30):
        s.append(1)
    s.extend([1, 1, 1])
    x = tf.reshape(tf.ones([1]), s)
    return x


x = reshaped()
consume(x)
assert x.shape.rank == 33
