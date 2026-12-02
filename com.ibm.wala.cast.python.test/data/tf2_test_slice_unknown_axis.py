# Test https://github.com/wala/ML/issues/1366: a slice `x[:k]` along an axis whose length is unknown
# has an extent of at most `k`, not exactly `k`.
import sys

import tensorflow as tf


def consume_known(x):
    assert x.shape == (5, 39)


def consume_unknown(x):
    assert x.shape == (5, 39)


def consume_reshaped(x):
    assert x.shape == (5, 39)


def consume_single_axis(x):
    assert x.shape == (5, 39)


def consume_dynamic(x):
    assert x.shape.as_list() == [None, 39]


def consume_mapped(x):
    assert x.shape == (2, 5, 39)


n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
consume_known(tf.zeros((5, 39))[:3000, :])
consume_unknown(tf.zeros((n, 39))[:3000, :])
consume_reshaped(tf.reshape(tf.zeros((n * 39,)), [-1, 39])[:3000, :])
consume_single_axis(tf.zeros((n, 39))[:3000])
consume_dynamic(tf.keras.Input(shape=(39,))[:3000, :])

dataset = tf.data.Dataset.range(4).map(lambda i: tf.zeros((n, 39))[:3000, :])
for batch in dataset.padded_batch(2):
    consume_mapped(batch)
