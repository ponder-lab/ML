# A flag whose default is False and which a call passes in a `**` spread of a parsed
# configuration, so a guard on the flag may be taken although the default alone would not take it.
import json

import tensorflow as tf


def consume(t):
    assert t.shape == (2, 3) and t.dtype == tf.float32


def check(t, flag=False):
    if flag:
        consume(t)
        return True
    return False


assert check(tf.ones([2, 3]), **json.loads('{"flag": true}'))
