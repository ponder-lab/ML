# Test: rows of tensors whose last axes differ, transposed by `zip(*rows)` and concatenated per
# column. The summary of `zip` joins the rows' positions, so each concatenation reads elements of
# both last axes; the concatenation reads each group that agrees off the concatenated axis as one
# result, so the column of deltas is a rank-3 tensor rather than an unknown one (wala/ML#1478).
import tensorflow as tf


def consume(t):
    pass


def head(features):
    rows = []
    for f in features:
        logits = tf.reshape(f, [tf.shape(f)[0], -1, 2])
        deltas = tf.reshape(f, [tf.shape(f)[0], -1, 4])
        rows.append([logits, deltas])
    columns = list(zip(*rows))
    logits, deltas = [tf.concat(list(c), axis=1) for c in columns]
    assert logits.shape == (1, 160, 2)
    assert deltas.shape == (1, 80, 4)
    consume(deltas)


head([tf.ones((1, 8, 8, 4)), tf.ones((1, 4, 4, 4))])
