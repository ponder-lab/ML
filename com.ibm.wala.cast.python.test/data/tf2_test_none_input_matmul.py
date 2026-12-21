# wala/ML#961: `tf.matmul` raises on an `a` that is None, so under a guard the analysis cannot
# decide, a call whose `a` is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def multiply(y, b):
    if FLAG:
        consume(tf.matmul(y, b))


multiply(None, tf.ones([2, 5]))
