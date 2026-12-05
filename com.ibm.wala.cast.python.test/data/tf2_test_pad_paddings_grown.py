# The input's rank is not resolved statically, so the result's rank is the number of `paddings`
# rows, which grow after the literal.
import tensorflow as tf


def f(x):
    assert x.shape == (3, 3, 1, 4)
    assert x.dtype == tf.float32


values = list(map(float, "1234"))
paddings = [[1, 1], [1, 1]]
paddings.append([0, 0])
paddings.append([0, 0])
f(tf.pad(tf.constant([[[values]]], dtype=tf.float32), paddings))
