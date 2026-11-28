# Test: two functions, each returning a call through one call site to the other or to a base
# function, so the site's callees are its result's candidates and the two functions' results form
# a cycle. The dispatch took the first callee with a generator, and a callee it had cut had none,
# so which function a walk entered first decided what both returned (wala/ML#1274). A subscript of
# a result reads the result's generator, where the result itself is typed by the dataflow. The
# depth is unknown to the analysis, so neither site's choice of callee is folded.
import sys

import tensorflow as tf


def f0(x, n):
    g = f1 if n > 0 else base0
    return g(x, n - 1)


def f1(x, n):
    g = f0 if n > 0 else base1
    return g(x, n - 1)


def base0(x, n):
    return tf.ones([2], tf.float32)


def base1(x, n):
    return tf.zeros([3, 3], tf.int32)


def consume(t):
    return t


n = len(sys.argv) + 1
r = f0(None, n)
assert r.shape == (2,), r.shape
assert r.dtype == tf.float32, r.dtype
assert r[0].shape == (), r[0].shape
consume(r[0])
s = f0(None, n - 1)
assert s.shape == (3, 3), s.shape
assert s.dtype == tf.int32, s.dtype
assert s[0].shape == (3,), s[0].shape
consume(s[0])
