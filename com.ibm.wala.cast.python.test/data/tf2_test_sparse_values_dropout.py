# The values of a dropped-out tf_sparse SparseMatrix's sparse tensor keep the matrix's dtype (gap D).
import tensorflow as tf
import tf_sparse as tfs


def consume(v):
    assert v.dtype == tf.float32


m = tfs.SparseMatrix([[0, 1], [1, 0]], value=tf.constant([1.0, 2.0]), shape=[2, 2])
consume(m.dropout(0.5, training=True).to_sparse_tensor().values)
