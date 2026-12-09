# Test https://github.com/wala/ML/issues/1430: a value read from a list by its position, where a
# write of that position stores a value the analysis does not hold, leaves an isinstance guard on it
# undecided.
import importlib
import json

import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.sparse.SparseTensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


def f(pair):
    x, n = pair
    if isinstance(x, tf.sparse.SparseTensor):
        x = tf.sparse.reorder(x)
        consume(x)


pair = [tf.zeros([3]), 1]
pair[0] = importlib.import_module(json.loads('"tensorflow"')).sparse.from_dense(
    tf.zeros([3])
)
f(pair)
