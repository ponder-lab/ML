# A flag whose default is False and which no call passes, read lexically by a nested function, so
# the guard on it is decided and the call it guards is not made.
import tensorflow as tf


def consume_never(t):
    assert False


def outer(t, flag=False):
    def inner():
        if flag:
            consume_never(t)
            return True
        return False

    return inner()


assert not outer(tf.ones([2, 3]))
