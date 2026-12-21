# wala/ML#961: `tf.stack` raises on a `values` element that is None, so under a guard the analysis
# cannot decide, a call one of whose elements is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def pair(y, t):
    if FLAG:
        consume(tf.stack([y, t]))


pair(None, tf.ones([3, 2]))
