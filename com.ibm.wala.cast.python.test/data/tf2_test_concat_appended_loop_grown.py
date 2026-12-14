# Test: a concatenation of a list appended to with a tensor whose non-axis extent a loop doubles is
# of an extent the analysis does not see, so its shape stays unknown rather than the extents a
# bounded read of the loop gives (wala/ML#1478).
import tensorflow as tf


def consume(t):
    pass


def grown(m):
    x = tf.ones((2, 2))
    for _ in range(m):
        x = tf.concat([x, x], axis=1)
    parts = []
    for _ in range(3):
        parts.append(x)
    return tf.concat(parts, axis=0)


g = grown(12)
assert g.shape == (6, 8192)
consume(g)
