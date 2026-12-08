# Test https://github.com/wala/ML/issues/1053: an `isinstance` test against `tf_sparse`'s
# `SparseMatrix` reads the objects the tested value may be.
import tensorflow as tf
import tf_sparse as tfs


def consume_dense(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, (tf.sparse.SparseTensor, tfs.SparseMatrix))


def consume_matrix_arm(x):
    assert x.shape == (2,)
    assert x.dtype == tf.float32


def consume_dense_arm(x):
    assert x.shape == (3,)
    assert x.dtype == tf.float32


def sample(data, index):
    if isinstance(data, (tf.sparse.SparseTensor, tfs.SparseMatrix)):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def pick_matrix(m):
    if isinstance(m, tfs.SparseMatrix):
        return tf.ones([2])
    return tf.zeros([3])


def pick_dense(m):
    if isinstance(m, tfs.SparseMatrix):
        return tf.ones([2])
    return tf.zeros([3])


index = tf.constant([2, 0, 1])

# The loop feeds the result back as the next round's argument, so a sparse result of the first arm
# would reach the test that guards it.
dense = tf.constant([5, 6, 7], dtype=tf.int32)
for _ in range(2):
    dense = sample(dense, index)
consume_dense(dense)

consume_matrix_arm(pick_matrix(tfs.eye(3)))
consume_dense_arm(pick_dense(tf.constant([1, 2, 3])))
