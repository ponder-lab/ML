# A flag whose default is False, which a nested function stores in a field from its enclosing
# function's parameter, and which a call passes in a `**` spread of a parsed configuration, so a
# guard on the field may be taken although the default alone would not take it.
import json

import tensorflow as tf


def consume(t):
    assert t.shape == (2, 3) and t.dtype == tf.float32


class Holder:
    def __init__(self):
        self.flag = False


def configure(holder, flag=False, **kwargs):
    def apply():
        holder.flag = flag

    apply()
    return holder


def run(holder, t):
    if holder.flag:
        consume(t)
        return True
    return False


assert run(configure(Holder(), **json.loads('{"flag": true}')), tf.ones([2, 3]))
