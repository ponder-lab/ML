# Test https://github.com/wala/ML/issues/1418: a cast whose input may be a `SparseMatrix` or a
# tensor of a shape the analysis cannot read takes no shape from the matrix, so its result's shape
# is unknown rather than the matrix's.
import os

import tensorflow as tf
import tf_sparse as tfs


def pick(matrix, shape):
    if matrix:
        return tfs.eye(2)
    return tf.reshape(tf.zeros(6, dtype=tf.float64), shape)


def consume(x):
    assert tf.is_tensor(x) and x.dtype == tf.float32


shape = [int(d) for d in os.environ.get("SHAPE", "2,3").split(",")]
consume(tf.cast(pick(os.environ.get("MATRIX") == "1", shape), tf.float32))
