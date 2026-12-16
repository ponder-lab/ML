# Test `len` of an array or a tensor as a size: the size of its leading axis (wala/ML#1254).
import os

import numpy as np
import tensorflow as tf


def consume_array_len(t):
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def consume_tensor_len(t):
    assert t.shape == (5,)
    assert t.dtype == tf.float32


def consume_either_len(t):
    assert t.shape in ((3,), (2,))
    assert t.dtype == tf.float32


def consume_unknown_len(t):
    assert t.shape == (6,)
    assert t.dtype == tf.float32


def consume_list_len(t):
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def consume_dense_units(t):
    assert t.shape == (2, 3)
    assert t.dtype == tf.float32


a = np.zeros((3, 4), dtype=np.float32)
assert len(a) == 3
consume_array_len(tf.ones([len(a)]))

t = tf.ones([5, 2])
assert len(t) == 5
consume_tensor_len(tf.ones([len(t)]))

for x in [np.zeros((3, 4)), np.zeros((2, 4))]:
    consume_either_len(tf.ones([len(x)]))

# A leading size read from the environment, which the analysis does not compute.
u = np.zeros((int(os.environ.get("LEADING", "6")), 4))
consume_unknown_len(tf.ones([len(u)]))

xs = [1, 2, 3]
consume_list_len(tf.ones([len(xs)]))

consume_dense_units(tf.keras.layers.Dense(len(a))(tf.ones([2, 4])))
