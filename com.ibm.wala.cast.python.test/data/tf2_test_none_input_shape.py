# wala/ML#961: `tf.shape` raises on an `input` that is None, so under a guard the analysis cannot
# decide, a call whose `input` is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def size(y):
    if FLAG:
        consume(tf.shape(y))


size(None)
