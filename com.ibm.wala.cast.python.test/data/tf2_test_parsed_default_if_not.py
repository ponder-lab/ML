# Test: a branch on a flag popped from a parameter replaced by `{}` when empty keeps both arms
# (wala/ML#1495).
import json

import tensorflow as tf


def consume(t):
    assert t.shape in ((2, 3), (4,))


def run(config):
    if not config:
        config = {}
    use_tf = config.pop("use_tf", False)
    consume(tf.ones([2, 3]) if use_tf else tf.ones([4]))


run(json.loads('{"use_tf": true}'))
