# A list literal that another name may alias, and that is appended to through it, is not read as empty by a `not` test (wala/ML#1399).
import sys

import tensorflow as tf


def pick(flag, a, b):
    xs = []
    ys = xs if flag else []
    ys.append(1)
    if not xs:
        return a
    return b


def consume(x):
    assert x.dtype == tf.int32


consume(pick(len(sys.argv) < 100, tf.zeros((2,)), tf.zeros((2,), tf.int32)))
