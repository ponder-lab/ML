# A shape extended by a display that is also used elsewhere is not read (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped():
    s = []
    for _ in range(2):
        s.append(1)
    tail = [3, 4]
    s.extend(tail)
    assert len(tail) == 2
    x = tf.reshape(tf.ones([12]), s)
    return x


x = reshaped()
consume(x)
assert x.shape == (1, 1, 3, 4)
