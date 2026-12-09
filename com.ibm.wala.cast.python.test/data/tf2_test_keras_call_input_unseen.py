# Test https://github.com/wala/ML/issues/1428: the copy a layer makes of its input list holds what
# the list holds, so a value the analysis does not hold, written into the list before the layer is
# applied, leaves an isinstance guard on the copy's element undecided.
import importlib
import json

import numpy as np
import tensorflow as tf


def consume(t):
    assert isinstance(t, tf.sparse.SparseTensor)
    assert t.shape == (3,)
    assert t.dtype == tf.float32


class Guarded(tf.keras.layers.Layer):

    def call(self, inputs):
        x, n = inputs
        if isinstance(x, tf.sparse.SparseTensor):
            consume(tf.sparse.reorder(x))
        return x


pair = [np.zeros([3], dtype=np.float32), 1]
pair[0] = importlib.import_module(json.loads('"tensorflow"')).sparse.from_dense(
    tf.zeros([3])
)
Guarded()(pair)
