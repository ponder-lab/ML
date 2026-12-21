# wala/ML#961: `tf.matmul` raises on a `b` that is None, so under a guard the analysis cannot
# decide, a call whose `b` is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def multiply(a, y):
    if FLAG:
        consume(tf.matmul(a, y))


multiply(tf.ones([3, 2]), None)
