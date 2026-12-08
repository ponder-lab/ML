# Test https://github.com/wala/ML/issues/1053: an `isinstance` test reads through casts only so
# deep, so past that depth a cast of a dense tensor may take either arm.
import tensorflow as tf


def consume(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32
    assert not isinstance(x, tf.sparse.SparseTensor)


def sample(data, index):
    if isinstance(data, tf.sparse.SparseTensor):
        data = tf.sparse.reorder(data)
    else:
        data = tf.gather(data, index)
    return data


index = tf.constant([2, 0, 1])
data = tf.cast(
    tf.cast(
        tf.cast(
            tf.cast(
                tf.cast(tf.constant([5, 6, 7], dtype=tf.int32), tf.int32), tf.int32
            ),
            tf.int32,
        ),
        tf.int32,
    ),
    tf.int32,
)
consume(sample(data, index))
