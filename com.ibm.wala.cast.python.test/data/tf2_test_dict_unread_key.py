# Test https://github.com/wala/ML/issues/1397: a value stored into a dictionary under a key the
# analysis cannot read is a value a read of the dictionary at any constant key may have.
import tensorflow as tf


def consume_added(x):
    assert x.shape == (2, 5)


def consume_int_key(x):
    assert x.shape == (2, 5)


def consume_get(x):
    assert x.shape == (2, 5)


def consume_method(x):
    assert x.shape == (3, 7)


def four(*args):
    return tf.ones([4, 4])


def consume_callee(x):
    assert x.shape == (2, 5)


class Box:
    pass


def read_in_callee(d):
    outer = Box()
    outer.inner = Box()
    outer.inner.d = d
    consume_callee(outer.inner.d["0"])


def added(k):
    # The store adds the key the read names.
    d = {}
    d[k] = tf.zeros([2, 5])
    consume_added(d["x"])


def int_key(i):
    d = {0: tf.ones([3, 7])}
    d[i] = tf.zeros([2, 5])
    consume_int_key(d[0])


def get(k):
    d = {"0": tf.ones([3, 7])}
    d[k] = tf.zeros([2, 5])
    consume_get(d.get("0", None))


def method(k):
    # A read of a method by name reads the method, not a value stored under an unread key, so the
    # call does not call the stored function.
    d = {"0": tf.ones([3, 7])}
    d[k] = four
    consume_method(d.get("0", None))


def callee(k):
    # The read is in a function the store's caller calls after storing, and its receiver arrives
    # through two attributes, after the store.
    d = {"0": tf.ones([3, 7])}
    d[k] = tf.zeros([2, 5])
    read_in_callee(d)


added(str("x"))
int_key(int("0"))
get(str(int("0")))
method(str(int("1")))
callee(str(int("0")))
