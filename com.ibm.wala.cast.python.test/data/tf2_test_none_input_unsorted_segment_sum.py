# wala/ML#961: `tf.math.unsorted_segment_sum` raises on a `data` that is None, so under a guard the
# analysis cannot decide, a call whose `data` is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def reduce(y, segment_ids):
    if FLAG:
        consume(tf.math.unsorted_segment_sum(y, segment_ids, 2))


reduce(None, tf.constant([0, 0, 1]))
