# Test that a `tf.while_loop`'s `shape_invariants` gives its loop variables the shapes the condition
# and the body see (wala/ML#1379): an accumulator the body grows has `None` on the growing axis,
# however its initial value reads.
import json
import os

import tensorflow as tf


def consume_cond(acc):
    return acc


def consume_body(acc):
    return acc


def consume_counter(i):
    assert i.shape == () and i.dtype == tf.int32
    return i


def consume_result(acc):
    assert acc.shape == (3, 4) and acc.dtype == tf.float32
    return acc


def consume_unknown_rank(acc):
    return acc


def consume_get_shape(i):
    assert i.shape == () and i.dtype == tf.int32
    return i


def consume_unread_axis(acc):
    return acc


def consume_maybe_none(acc):
    assert acc.shape[0] is None or acc.shape[0] >= 0
    assert acc.shape[1] in (None, 4)
    return acc


def consume_unknown_initial(acc):
    assert acc.shape[0] is None or acc.shape[0] >= 0
    assert acc.shape[1] == 4
    return acc


def consume_kept(acc):
    assert acc.shape == (2, 4) and acc.dtype == tf.float32
    return acc


def grow(n):
    acc = tf.zeros([0, 4])

    def cond(i, acc):
        consume_cond(acc)
        return i < n

    def body(i, acc):
        consume_body(acc)
        consume_counter(i)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    _, acc = tf.while_loop(
        cond,
        body,
        [tf.constant(0), acc],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, 4])],
    )
    return acc


def grow_unknown(n):
    acc = tf.zeros([0, 4])
    i = tf.constant(0)

    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_unknown_rank(acc)
        consume_get_shape(i)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(cond, body, [i, acc], [i.get_shape(), tf.TensorShape(None)])[1]


def grow_unread(n):
    width = int(os.environ.get("LOOP_WIDTH", "4"))
    acc = tf.zeros([0, 4])

    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_unread_axis(acc)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), acc],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, width])],
    )[1]


def grow_maybe_none(n, flag):
    width = None if flag else 4
    acc = tf.zeros([0, 4])

    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_maybe_none(acc)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), acc],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, width])],
    )[1]


def grow_unknown_initial(n):
    acc = tf.zeros(json.loads("[0, 4]"))

    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_unknown_initial(acc)
        return i + 1, tf.concat([acc, tf.ones([1, 4])], axis=0)

    return tf.while_loop(
        cond,
        body,
        [tf.constant(0), acc],
        shape_invariants=[tf.TensorShape([]), tf.TensorShape([None, 4])],
    )[1]


def keep(n):
    def cond(i, acc):
        return i < n

    def body(i, acc):
        consume_kept(acc)
        return i + 1, acc + 1.0

    return tf.while_loop(cond, body, [tf.constant(0), tf.zeros([2, 4])])[1]


consume_result(grow(3))
grow_unknown(3)
grow_unread(3)
keep(3)
tf.function(grow)(3)
tf.function(grow_unknown)(3)
tf.function(grow_unread)(3)
grow_unknown_initial(3)
tf.function(grow_unknown_initial)(3)
grow_maybe_none(3, True)
grow_maybe_none(3, False)
tf.function(grow_maybe_none)(3, True)
tf.function(grow_maybe_none)(3, False)
