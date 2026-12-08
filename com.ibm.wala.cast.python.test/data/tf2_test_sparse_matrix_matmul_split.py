# Test https://github.com/wala/ML/issues/1418: `SparseMatrix.matmul` of `tf_sparse` splitting its
# product's computation is the same dense product.
import tensorflow as tf
import tf_sparse as tfs


def consume(t):
    assert isinstance(t, tf.Tensor)
    assert t.shape == (3, 4)
    assert t.dtype == tf.float32


adj = tfs.SparseMatrix([[0, 1], [1, 0]], tf.ones([2]), [3, 3])
consume(adj.matmul(tf.ones([3, 4]), num_or_size_splits=2))
