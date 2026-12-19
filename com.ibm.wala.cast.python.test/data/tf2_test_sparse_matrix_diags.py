# Test https://github.com/wala/ML/issues/1418: `tf_sparse.diags` is a square matrix as wide as its diagonal.
import tensorflow as tf
import tf_sparse as tfs


def consume(x):
    assert isinstance(x, tfs.SparseMatrix)
    assert tuple(x.shape) == (3, 3)
    assert x.dtype == tf.float32


consume(tfs.diags(tf.constant([1.0, 2.0, 3.0])))
