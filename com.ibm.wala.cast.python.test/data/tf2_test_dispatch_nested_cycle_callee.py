# Test: a call site whose callees are a function whose return comes from a recursion of its own and
# a base function. The recursion is a cycle inside the first callee's dispatch, not one the call is
# in, so the call reads its first callee whichever value a walk entered first (wala/ML#1274). That
# drops the base function's tensor, as a call with several callees does (wala/ML#1356).
import sys

import tensorflow as tf


def h1(x, n):
    if n > 0:
        return h2(x, n - 1)
    return tf.ones([2], tf.float32)


def h2(x, n):
    if n > 0:
        return h1(x, n - 1)
    return tf.ones([2], tf.float32)


def k(x, n):
    return tf.zeros([3, 3], tf.int32)


def call(c, n):
    g = h1 if c else k
    return g(None, n)


def consume(t):
    return t


n = len(sys.argv) + 1
r = call(n > 0, n)
assert r[0].shape == (), r[0].shape
assert r.dtype == tf.float32, r.dtype
consume(r[0])
s = call(n < 0, n)
assert s[0].shape == (3,), s[0].shape
assert s.dtype == tf.int32, s.dtype
consume(s[0])
