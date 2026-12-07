# Test https://github.com/wala/ML/issues/1354: `tf.sparse.sparse_dense_matmul` returns the dense
# product of its sparse and dense operands, after the adjoints.
import tensorflow as tf


def consume_product(x):
    assert x.shape == (2, 4)
    assert x.dtype == tf.float32


def consume_keywords(x):
    assert x.shape == (2, 4)
    assert x.dtype == tf.float32


def consume_reordered(x):
    assert x.shape == (2, 4)
    assert x.dtype == tf.float32


def consume_adjoint_a(x):
    assert x.shape == (2, 6)
    assert x.dtype == tf.float32


def consume_adjoint_b(x):
    assert x.shape == (2, 5)
    assert x.dtype == tf.float32


sp = tf.SparseTensor(indices=[[0, 0], [1, 2]], values=[1.0, 2.0], dense_shape=[2, 3])
consume_product(tf.sparse.sparse_dense_matmul(sp, tf.ones([3, 4])))
consume_keywords(tf.sparse.sparse_dense_matmul(sp_a=sp, b=tf.ones([3, 4])))

unordered = tf.SparseTensor(
    indices=[[1, 0], [0, 2]], values=[1.0, 2.0], dense_shape=[2, 3]
)
consume_reordered(
    tf.sparse.sparse_dense_matmul(tf.sparse.reorder(unordered), tf.ones([3, 4]))
)

tall = tf.SparseTensor(indices=[[0, 0], [2, 1]], values=[1.0, 2.0], dense_shape=[3, 2])
consume_adjoint_a(tf.sparse.sparse_dense_matmul(tall, tf.ones([3, 6]), adjoint_a=True))

consume_adjoint_b(tf.sparse.sparse_dense_matmul(sp, tf.ones([5, 3]), adjoint_b=True))
