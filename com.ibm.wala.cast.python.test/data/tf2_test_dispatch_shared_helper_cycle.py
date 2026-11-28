# Test: a call site whose two callees each call a helper that calls back into the caller, the
# second through a function of its own, so both callees' results are in the caller's cycle. The
# second callee reaches the cycle through a helper an earlier callee's dispatch had already left,
# so whether it reached the cycle is read off the helper, not off the numbers its cut lowered
# (wala/ML#1274).
import sys

import tensorflow as tf


def v(x, n):
    g = c1 if n > 0 else c2
    return g(x, n)


def c1(x, n):
    return a(x, n)


def c2(x, n):
    if n > 1:
        return b(x, n)
    return tf.zeros([3, 3], tf.int32)


def b(x, n):
    return a(x, n)[0]


def a(x, n):
    if n > 0:
        return v(x, n - 1)
    return tf.ones([2], tf.float32)


def consume(t):
    return t


n = len(sys.argv) + 1
r = v(None, n)
assert r.shape == (3, 3), r.shape
assert r.dtype == tf.int32, r.dtype
consume(r[0])
