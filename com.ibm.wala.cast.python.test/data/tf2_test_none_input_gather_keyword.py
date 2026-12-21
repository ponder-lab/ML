# wala/ML#961: `tf.gather` raises on a `params` that is None, so under a guard the analysis cannot
# decide, a call whose `params`, passed by keyword, is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def take(y, idx):
    if FLAG:
        consume(tf.gather(params=y, indices=idx))


take(None, tf.constant([0, 2]))
