# wala/ML#961: a matrix product with `@` raises on a left operand that is None, so under a guard the
# analysis cannot decide, a product whose left operand is only ever None reads no tensor.
import sys

import tensorflow as tf

# A guard the analysis cannot decide. It is false at run time, so the guarded call never runs.
FLAG = len(sys.argv) > 99


def consume(r):
    pass


def multiply(y, b):
    if FLAG:
        consume(y @ b)


multiply(None, tf.ones([2, 5]))
