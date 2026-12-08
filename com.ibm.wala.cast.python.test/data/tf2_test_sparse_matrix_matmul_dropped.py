# Test https://github.com/wala/ML/issues/1418: `SparseMatrix.dropout` of `tf_sparse` is a sparse
# matrix, whose product with a dense tensor is dense.
import tensorflow as tf
import tf_sparse as tfs


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3, 2)
    assert t.dtype == tf.float32


adj = tfs.SparseMatrix([[0, 1], [1, 0]], tf.ones([2]), [3, 3])
consume(adj.dropout(0.5, training=True).matmul(tf.ones([3, 2])))
