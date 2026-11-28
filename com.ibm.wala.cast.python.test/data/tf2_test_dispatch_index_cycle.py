# Test: a recursive function that returns its recursive call's result through a constant index into
# a tuple literal, so the read's candidates at the index reach the function's own return value
# (wala/ML#1274).
import sys

import tensorflow as tf


def f(x, n):
    if n > 0:
        t = (f(x, n - 1), n)
        return t[0]
    return x


def consume(t):
    return t


r = f(tf.ones([2], tf.float32), len(sys.argv) + 1)
assert r.shape == (2,), r.shape
assert r.dtype == tf.float32, r.dtype
consume(r)
