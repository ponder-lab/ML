import json

import tensorflow as tf


def f(a):
    assert a.shape == (2, 3)
    assert a.dtype == tf.float32


shape = []
shape.append(json.loads("2"))
shape.append(json.loads("3"))
f(tf.zeros(shape))
