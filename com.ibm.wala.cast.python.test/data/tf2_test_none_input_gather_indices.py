# wala/ML#961: `tf.gather` raises on an `indices` that is None, so under a guard the analysis cannot
# decide, a call whose `indices` is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def take(params, y):
    if FLAG:
        consume(tf.gather(params, y))


take(tf.ones([3, 2]), None)
