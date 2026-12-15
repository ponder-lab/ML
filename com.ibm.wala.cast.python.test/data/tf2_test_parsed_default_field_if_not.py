# Test: a branch on a field popped from a parsed configuration replaced by `{}` when empty keeps
# both arms (wala/ML#1339).
import json

import tensorflow as tf


def consume(t):
    assert t.shape in ((2, 3), (4,))


class DatasetConfig:
    def __init__(self, config=None):
        if not config:
            config = {}
        self.use_tf = config.pop("use_tf", False)


def run(cfg):
    consume(tf.ones([2, 3]) if cfg.use_tf else tf.ones([4]))


run(DatasetConfig(json.loads('{"use_tf": true}')))
