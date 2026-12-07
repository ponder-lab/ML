# Test https://github.com/wala/ML/issues/1053: an `isinstance` test against a sparse class decides
# the arm a dense value never takes, even where the arm's own result would reach the test.
import tensorflow as tf


def consume_dense(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def consume_tuple(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def consume_sparse(x):
    assert isinstance(x, tf.sparse.SparseTensor)
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_unmodeled(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def consume_class_value(x):
    assert x.shape in ((2,), (3,))
    assert x.dtype == tf.float32


def consume_cast_dense(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def consume_cast_sparse(x):
    assert isinstance(x, tf.sparse.SparseTensor)
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_cast_loop(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def consume_from_dense(x):
    assert isinstance(x, tf.sparse.SparseTensor)
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def sample(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_tuple(data, index):
    if isinstance(data, (tf.sparse.SparseTensor, tf.SparseTensor)):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_sparse(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_unmodeled(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_cast_dense(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_cast_sparse(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def sample_cast_loop(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


def pick(x, cls):
    if isinstance(x, cls):
        return tf.ones([2])
    return tf.zeros([3])


def sample_from_dense(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


index = tf.constant([2, 0, 1])

# Each loop feeds the result back as the next round's argument, so a sparse result of the first
# arm would reach the test that guards it.
dense = tf.constant([5, 6, 7], dtype=tf.int32)
for _ in range(2):
    dense = sample(dense, index)
consume_dense(dense)

dense_tuple = tf.constant([5, 6, 7], dtype=tf.int32)
for _ in range(2):
    dense_tuple = sample_tuple(dense_tuple, index)
consume_tuple(dense_tuple)

# A sparse argument takes the first arm alone.
sparse = tf.sparse.SparseTensor(
    indices=[[0], [2]], values=tf.constant([5, 7], dtype=tf.int32), dense_shape=[3]
)
for _ in range(2):
    sparse = sample_sparse(sparse, index)
consume_sparse(sparse)

# A sparse argument `tf.sparse.from_dense` makes, which the model allocates as a dense tensor.
from_dense = tf.sparse.from_dense(tf.constant([5, 0, 7], dtype=tf.int32))
for _ in range(2):
    from_dense = sample_from_dense(from_dense, index)
consume_from_dense(from_dense)

# A cast of a value no summary models (`tf.roll`): what the cast's input holds is not seen, so the
# test decides nothing and both arms are kept.
unmodeled = tf.cast(
    tf.roll(tf.constant([5, 6, 7], dtype=tf.int32), shift=1, axis=0), tf.int32
)
consume_unmodeled(sample_unmodeled(unmodeled, index))

# A class value that holds one of two classes: an instance of one is not an instance of the class
# the value holds.
for cls in [tf.sparse.SparseTensor, list]:
    consume_class_value(pick(sparse, cls))

# A cast keeps a sparse tensor sparse and a dense one dense, so the test reads through it.
cast_dense = tf.cast(tf.constant([5, 6, 7], dtype=tf.int64), tf.int32)
for _ in range(2):
    cast_dense = sample_cast_dense(cast_dense, index)
consume_cast_dense(cast_dense)

cast_sparse = tf.cast(
    tf.sparse.SparseTensor(
        indices=[[0], [2]], values=tf.constant([5, 7], dtype=tf.int64), dense_shape=[3]
    ),
    tf.int32,
)
for _ in range(2):
    cast_sparse = sample_cast_sparse(cast_sparse, index)
consume_cast_sparse(cast_sparse)

# The cast's result feeds back to its own input, so the cast is on its own walk.
cast_loop = tf.constant([5, 6, 7], dtype=tf.int32)
for _ in range(2):
    cast_loop = sample_cast_loop(tf.cast(cast_loop, tf.int32), index)
consume_cast_loop(cast_loop)
