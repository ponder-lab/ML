# Test https://github.com/wala/ML/issues/1418: a cast never makes a `SparseMatrix`, nor a dense
# copy of one, so a cast whose input may be a matrix neither passes a test against the class nor
# gives its result the matrix's type.
import tensorflow as tf
import tf_sparse as tfs


def to_dense(x):
    if x.shape[0] > 3:
        return tf.cast(x, tf.float32)
    return tf.zeros((3, 3))


def consume_matrix(x):
    assert isinstance(x, tfs.SparseMatrix)


def consume_dense(x):
    assert tf.is_tensor(x) and tuple(x.shape) == (3, 3) and x.dtype == tf.float32


y = to_dense(tfs.eye(2))
if isinstance(y, tfs.SparseMatrix):
    consume_matrix(y)
else:
    consume_dense(y)
