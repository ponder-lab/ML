# Test: an einsum whose operands' members exceed the composition cap keeps a dynamic axis and an
# agreed size rather than degrading every axis to unresolved.
import sys

import tensorflow as tf


def consume(r):
    pass


n = len(sys.argv)
if n > 5:
    x = tf.keras.Input(shape=(4, 8))
elif n > 4:
    x = tf.ones((2, 4, 8))
else:
    x = tf.ones((3, 4, 8))
if n > 3:
    w = tf.ones((8, 5))
elif n > 2:
    w = tf.ones((8, 6))
else:
    w = tf.ones((8, 7))
r = tf.einsum("BFH,HO->BFO", x, w)
assert r.shape == (3, 4, 7)
assert r.dtype == tf.float32
consume(r)
