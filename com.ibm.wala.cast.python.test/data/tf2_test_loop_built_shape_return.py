# A loop whose body may return is not counted (wala/ML#1245).
import tensorflow as tf


def consume(t):
    pass


def reshaped(early):
    s = []
    for _ in range(3):
        s.append(1)
        if early:
            return tf.ones([5])
    return tf.reshape(tf.ones([1]), s)


x = reshaped(False)
consume(x)
assert x.shape == (1, 1, 1)
