# A flag whose default is False, which a constructor passes on from a comprehension to the objects
# that store it, and which a call passes in a `**` spread of a parsed configuration, so a guard on a
# stored flag may be taken although the default alone would not take it.
import json

import tensorflow as tf


def consume(t):
    assert t.shape == (2, 3) and t.dtype == tf.float32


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
        self.blocks = [Block(flag=flag) for _ in range(2)]


assert all(
    b.run(tf.ones([2, 3])) for b in Outer(4, **json.loads('{"flag": true}')).blocks
)
