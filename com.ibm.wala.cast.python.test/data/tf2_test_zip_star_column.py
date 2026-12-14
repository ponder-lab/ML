# Test: a column subscripted off `list(zip(*rows))`, where each row is a list of tensors whose last
# axes differ, and concatenated. The column holds one position of each row, so the concatenation
# reads only the deltas (wala/ML#1486).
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
    deltas = tf.concat(list(columns[1]), axis=1)
    assert deltas.shape == (1, 80, 4)
    consume(deltas)


head([tf.ones((1, 8, 8, 4)), tf.ones((1, 4, 4, 4))])
