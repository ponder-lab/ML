import json

import tensorflow as tf


def f(a):
    assert a.shape == (3,)
    assert a.dtype == tf.int32


values = [1, 2]
values.append(json.loads("3"))
f(tf.constant(values))
