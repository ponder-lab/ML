# A list passed to a function the analysis does not resolve may be added to, so a `not` test of it is not read as empty (wala/ML#1399).
import json

import tensorflow as tf


def pick(a, b):
    xs = []
    json.dumps(xs)
    if not xs:
        return a
    return b


def consume(x):
    assert x.dtype == tf.float32


consume(pick(tf.zeros((2,)), tf.zeros((2,), tf.int32)))
