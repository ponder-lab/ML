# Test a `Dense` layer whose size the analysis cannot read (wala/ML#1112): its output's last axis is
# the size, a fixed runtime integer, not the input's last axis.
import json
import os

import tensorflow as tf


def consume_env(x):
    assert x.shape == (2, 4) and x.dtype == tf.float32


def consume_config(x):
    assert x.shape == (2, 105, 227) and x.dtype == tf.float32


def consume_literal(x):
    assert x.shape == (2, 4) and x.dtype == tf.float32


class Sized(tf.keras.layers.Dense):

    def __init__(self, n):
        super().__init__(n)


def consume_sized(x):
    assert x.shape == (2, 4) and x.dtype == tf.float32


units = int(os.environ.get("DENSE_UNITS", "4"))
consume_env(tf.keras.layers.Dense(units)(tf.random.normal([2, 3])))

config = json.loads('{"units": 227}')
consume_config(tf.keras.layers.Dense(**config)(tf.random.normal([2, 105, 144])))

consume_literal(tf.keras.layers.Dense(4)(tf.random.normal([2, 3])))

consume_sized(Sized(4)(tf.random.normal([2, 3])))
