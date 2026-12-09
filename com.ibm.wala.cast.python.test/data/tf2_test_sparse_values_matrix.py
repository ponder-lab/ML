# The values of a tf_sparse SparseMatrix's sparse tensor are the matrix's values (gap D).
import tensorflow as tf
import tf_sparse as tfs


def consume(v):
    assert v.shape == (2,) and v.dtype == tf.float32


m = tfs.SparseMatrix([[0, 1], [1, 0]], value=tf.constant([1.0, 2.0]), shape=[2, 2])
consume(m.to_sparse_tensor().values)
