# Test https://github.com/wala/ML/issues/1418: `SparseMatrix.matmul` of `tf_sparse` is the dense
# product of a sparse matrix and a dense tensor, and `SparseMatrix.dropout` is a sparse matrix.
import tensorflow as tf
import tf_sparse as tfs


def consume_product(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3, 2)
    assert t.dtype == tf.float32


def consume_dropped(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3, 2)
    assert t.dtype == tf.float32


def consume_split(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3, 4)
    assert t.dtype == tf.float32


adj = tfs.SparseMatrix([[0, 1], [1, 0]], tf.ones([2]), [3, 3])
consume_product(adj.matmul(tf.ones([3, 2])))
consume_dropped(adj.dropout(0.5, training=True).matmul(tf.ones([3, 2])))
consume_split(adj.matmul(tf.ones([3, 4]), num_or_size_splits=2))
