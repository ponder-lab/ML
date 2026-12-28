# Test https://github.com/wala/ML/issues/1565: a reduction inside a function whose `axis` is a
# module global reads the global's values, not a `None` the module never binds it to, and
# https://github.com/wala/ML/issues/1568: one bound to `None` and to `1` on separate branches, in
# either order, reads both.
import os

import tensorflow as tf


def consume_unread(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.float32


def consume_unread_keyword(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.float32


def consume_unread_all_keywords(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.float32


def consume_unread_reduced(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_length(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.float32


def consume_literal(x):
    assert x.shape == (2, 1)
    assert x.dtype == tf.float32


def consume_none(x):
    assert x.shape == (1, 1)
    assert x.dtype == tf.float32


def consume_maybe_none(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_maybe_none_reversed(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_maybe_none_expression(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def consume_maybe_none_unread(x):
    assert x.shape in ((1, 1), (2, 1))
    assert x.dtype == tf.float32


def f(t):
    consume_unread(tf.reduce_sum(t, ax, keepdims=True))


def g(t):
    consume_unread_keyword(tf.reduce_sum(t, axis=ax, keepdims=True))


def p(t):
    consume_unread_all_keywords(tf.reduce_sum(input_tensor=t, axis=ax, keepdims=True))


def h(t):
    consume_unread_reduced(tf.reduce_sum(t, ax))


def k(t):
    consume_length(tf.reduce_sum(t, n, keepdims=True))


def m(t):
    consume_literal(tf.reduce_sum(t, one, keepdims=True))


def r(t):
    consume_none(tf.reduce_sum(t, nothing, keepdims=True))


def q(t):
    consume_maybe_none(tf.reduce_sum(t, z, keepdims=True))


def s(t):
    consume_maybe_none_reversed(tf.reduce_sum(t, rev, keepdims=True))


def u(t):
    consume_maybe_none_expression(tf.reduce_sum(t, w, keepdims=True))


def v(t):
    consume_maybe_none_unread(tf.reduce_sum(t, y, keepdims=True))


ax = int(os.environ.get("REDUCE_AXIS", "1"))
n = len("a")
one = 1
nothing = None
if os.environ.get("REDUCE_NONE"):
    z = None
else:
    z = 1
if os.environ.get("REDUCE_NONE"):
    rev = 1
else:
    rev = None
if os.environ.get("REDUCE_NONE"):
    y = None
else:
    y = int(os.environ.get("REDUCE_AXIS", "1"))
w = None if os.environ.get("REDUCE_NONE") else 1
f(tf.ones((2, 3)))
g(tf.ones((2, 3)))
p(tf.ones((2, 3)))
h(tf.ones((2, 3)))
k(tf.ones((2, 3)))
m(tf.ones((2, 3)))
r(tf.ones((2, 3)))
q(tf.ones((2, 3)))
s(tf.ones((2, 3)))
u(tf.ones((2, 3)))
v(tf.ones((2, 3)))
