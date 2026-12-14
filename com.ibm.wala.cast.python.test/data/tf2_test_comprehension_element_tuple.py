# Test: rows of tensors whose last axes differ, transposed by `zip(*rows)` and concatenated per
# column over a `tuple` copy of the column, then unpacked. The second element is computed from the
# second column alone, so it is the deltas' concatenation (wala/ML#1486).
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
    logits, deltas = [tf.concat(tuple(c), axis=1) for c in columns]
    assert logits.shape == (1, 160, 2)
    assert deltas.shape == (1, 80, 4)
    consume(deltas)


head([tf.ones((1, 8, 8, 4)), tf.ones((1, 4, 4, 4))])
