# Test a `tf.reduce_all` and a `tf.reduce_any` over an input the analysis can't read.
import json

import tensorflow as tf


def consume_all(x):
    assert x.shape == ()
    assert x.dtype == tf.bool


def consume_any(x):
    assert x.shape == ()
    assert x.dtype == tf.bool


mask = json.loads("[true, false]")
consume_all(tf.reduce_all(mask))
consume_any(tf.math.reduce_any(input_tensor=mask))
