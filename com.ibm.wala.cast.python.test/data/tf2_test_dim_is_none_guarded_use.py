# A list used inside the arm its own `not` test guards does not decide the test from within that test, so the analysis completes with both arms (wala/ML#1399).
import tensorflow as tf


def pick(a, b):
    xs = []
    if not xs:
        print(xs)
        return a
    return b


def consume(x):
    assert x.dtype == tf.float32


consume(pick(tf.zeros((2,)), tf.zeros((2,), tf.int32)))
