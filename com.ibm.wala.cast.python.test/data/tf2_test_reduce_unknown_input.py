# Test a reduction whose input has an unknown shape (wala/ML#1380): a reduction over every axis is a
# scalar whatever the input's rank, while one that keeps its axes, or reduces a given axis, depends on
# the rank.
import json

import tensorflow as tf


def consume_omitted(t):
    assert t.shape == () and t.dtype == tf.float32


def consume_none(t):
    assert t.shape == () and t.dtype == tf.float32


def consume_keep(t):
    assert t.shape == (1, 1) and t.dtype == tf.float32


def consume_axis(t):
    assert t.shape == (3,) and t.dtype == tf.float32


def consume_unread_axis(t):
    assert t.shape == (3,) and t.dtype == tf.float32


def consume_unread_keep(t):
    assert t.shape == (1, 1) and t.dtype == tf.float32


def consume_argmax(t):
    assert t.shape == (3,) and t.dtype == tf.int64


unknown = tf.ones(json.loads("[2, 3]"))
consume_omitted(tf.reduce_max(unknown))
consume_none(tf.reduce_sum(unknown, axis=None))
consume_keep(tf.reduce_max(unknown, keepdims=True))
consume_axis(tf.reduce_sum(unknown, axis=0))
consume_unread_axis(tf.reduce_sum(unknown, axis=json.loads("0")))
consume_unread_keep(tf.reduce_max(unknown, keepdims=json.loads("true")))
consume_argmax(tf.argmax(unknown))
