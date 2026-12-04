import tensorflow as tf


def consume_stack(x):
    assert x.shape == (2, 3, 7) and x.dtype == tf.float32
    return x


def consume_concat(x):
    assert x.shape == (6, 7) and x.dtype == tf.float32
    return x


def consume_ragged(x):
    assert x.shape.as_list() == [2, None] and x.dtype == tf.int32
    return x


def consume_slices(x):
    assert x.shape == (3, 7) and x.dtype == tf.float32
    return x


def stack(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([3, 7])
    return consume_stack(tf.stack(xs))


def concat(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([3, 7])
    return consume_concat(tf.concat(xs, 0))


def ragged(i):
    rows = [[1, 2], [3]]
    rows[i] = [4, 5, 6]
    return consume_ragged(tf.ragged.constant(rows))


def slices(i):
    xs = [tf.ones([3, 7]), tf.ones([3, 7])]
    xs[i] = tf.zeros([3, 7])
    for x in tf.data.Dataset.from_tensor_slices(xs):
        consume_slices(x)


stack(int("0"))
concat(int("1"))
ragged(int("0"))
slices(int("1"))
