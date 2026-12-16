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


def consume_param_len(t):
    assert t.shape in ((10,), (3,), (2,))
    assert t.dtype == tf.float32


def ones_of(n):
    consume_param_len(tf.ones([n]))


def consume_nested_len(t):
    assert t.shape in ((10,), (3,))
    assert t.dtype == tf.float32


def ones_nested(n):
    consume_nested_len(tf.ones([n]))


def wrap_inner(m):
    ones_nested(m)


def wrap(m):
    wrap_inner(m)


def consume_dataset_len(t):
    assert t.shape == (5,)
    assert t.dtype == tf.float32


def consume_method_len(t):
    assert t.shape == (3,)
    assert t.dtype == tf.float32


class Maker:
    def ones(self, n):
        consume_method_len(tf.ones([n]))


def consume_starred_len(t):
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def ones_starred(n):
    consume_starred_len(tf.ones([n]))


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

# A length computed in the caller reaches the shape through a parameter, beside a literal.
ones_of(10)
for x in [np.zeros((3, 4)), np.zeros((2, 4))]:
    ones_of(len(x))

# The length of a dataset is its number of elements, 5, not the size of an element's leading axis, 3.
ds = tf.data.Dataset.from_tensor_slices(np.zeros((5, 3), dtype=np.float32))
assert len(ds) == 5
consume_dataset_len(tf.ones([len(ds)]))

# A length passed to a method, through its receiver.
Maker().ones(len(a))

# A length passed by a starred argument.
ones_starred(*[len(a)])

# A literal and a length reach one node of `ones_nested`, which two-deep call strings cannot tell
# apart, each through its own nodes of `wrap_inner` and `wrap`.
wrap(10)
wrap(len(a))
