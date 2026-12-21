# wala/ML#961: `tf.gather` raises on a `params` that is None, so in a context where `params` is only
# ever None its call reads no tensor, while a context passing a tensor keeps the result's type. The
# guard keeps the arm in both contexts, since the analysis cannot decide `FLAG`.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def take(y, idx):
    if y is not None or FLAG:
        r = tf.gather(y, idx)
        assert r.shape == (2, 3) and r.dtype == tf.float32
        consume(r)


idx = tf.constant([0, 2])
take(None, idx)
take(tf.ones([3, 3]), idx)
