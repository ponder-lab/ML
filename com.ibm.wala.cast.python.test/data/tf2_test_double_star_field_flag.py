# A flag whose default is False, which a constructor passes on to the object that stores it, and
# which a call passes in a `**` spread of a parsed configuration, so a guard on the stored flag may
# be taken although the default alone would not take it. A second holder is built without the
# spread, so its guard is decided.
import json

import tensorflow as tf


def consume(t):
    assert t.shape == (2, 3) and t.dtype == tf.float32


def consume_never(t):
    assert False


class Block:
    def __init__(self, flag=False):
        self.flag = flag

    def run(self, t):
        if self.flag:
            consume(t)
            return True
        return False


class Outer:
    def __init__(self, units, flag=False, **kwargs):
        self.block = Block(flag=flag)


class Plain:
    def __init__(self, flag=False):
        self.flag = flag

    def run(self, t):
        if self.flag:
            consume_never(t)
            return True
        return False


assert Outer(4, **json.loads('{"flag": true}')).block.run(tf.ones([2, 3]))
assert not Plain().run(tf.ones([2, 3]))
