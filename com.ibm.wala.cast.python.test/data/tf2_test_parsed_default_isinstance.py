# Test: a type test of a value a parsed configuration's `get` yields keeps both arms (wala/ML#1339).
import json

import tensorflow as tf


def consume(t):
    assert t.shape in ((2, 3), (4,))


def run(config):
    n = config.get("n", "three")
    consume(tf.ones([2, 3]) if isinstance(n, int) else tf.ones([4]))


run(json.loads('{"n": 3}'))
