# Test https://github.com/wala/ML/issues/1420: `tf.argsort`, `tf.math.cumsum` and the sorted
# segment reductions, and a top-k selection per segment built from them.
import tensorflow as tf


def consume_argsort(x):
    assert x.shape == (3,)
    assert x.dtype == tf.int32


def consume_argsort_matrix(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.int32


def consume_cumsum(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


# Each segment reduction's leading axis is `None` in TensorFlow's static shape.
def consume_segment_sum(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.float32


def consume_segment_max(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.float32


def consume_segment_mean(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.float32


def consume_segment_min(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.float32


def consume_segment_prod(x):
    assert x.shape == (2, 2)
    assert x.dtype == tf.float32


def consume_topk(x):
    assert x.shape == (2,)
    assert x.dtype == tf.int32


def topk(source_index, score, k):
    perm = tf.argsort(source_index)
    sorted_index = tf.gather(source_index, perm)
    sorted_score = tf.reshape(tf.gather(score, perm), [-1])
    num_targets = tf.shape(sorted_index)[0]
    counts = tf.math.segment_sum(tf.ones([num_targets], dtype=tf.int32), sorted_index)
    num_cols = tf.reduce_max(counts)
    num_sources = tf.shape(counts)[0]
    before = tf.concat(
        [tf.zeros([1], dtype=tf.int32), tf.math.cumsum(counts)[:-1]], axis=0
    )
    position = tf.range(0, num_targets) - tf.gather(before, sorted_index)
    matrix = tf.fill([num_sources, num_cols], tf.reduce_min(sorted_score) - 1.0)
    matrix = tf.tensor_scatter_nd_update(
        matrix, tf.stack([sorted_index, position], axis=1), sorted_score
    )
    order = tf.argsort(matrix, axis=-1, direction="DESCENDING")
    node_k = tf.math.minimum(tf.fill([num_sources], k), counts)
    row, col = tf.meshgrid(
        tf.range(num_sources), tf.range(tf.reduce_max(node_k)), indexing="ij"
    )
    row = tf.reshape(row, [-1])
    col = tf.reshape(col, [-1])
    mask = tf.less(col, tf.gather(node_k, row))
    row = tf.boolean_mask(row, mask)
    col = tf.boolean_mask(col, mask)
    picked = tf.gather(before, row) + tf.gather_nd(order, tf.stack([row, col], axis=1))
    return tf.gather(perm, picked)


index = tf.constant([0, 0, 1])
data = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

consume_argsort(tf.argsort(index))
consume_argsort_matrix(
    tf.argsort(tf.constant([[0.5, 0.2], [0.1, 0.9]]), axis=-1, direction="DESCENDING")
)
consume_cumsum(tf.math.cumsum(tf.constant([1, 2])))
consume_segment_sum(tf.math.segment_sum(data, index))
consume_segment_max(tf.math.segment_max(data, index))
consume_segment_mean(tf.math.segment_mean(data, index))
consume_segment_min(tf.math.segment_min(data, index))
consume_segment_prod(tf.math.segment_prod(data, index))
consume_topk(tf.gather(index, topk(index, tf.constant([0.5, 0.2, 0.9]), 1)))
