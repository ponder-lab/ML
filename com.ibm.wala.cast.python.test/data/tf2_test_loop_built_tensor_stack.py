# A stack of tensors appended in a loop over a range (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    ts = []
    for _ in range(3):
        ts.append(tf.ones([2]))
    x = tf.stack(ts)
    return x


x = reshaped()
consume(x)
assert x.shape == (3, 2)
