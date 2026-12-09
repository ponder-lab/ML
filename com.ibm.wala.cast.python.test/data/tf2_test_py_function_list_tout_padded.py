# A dataset mapped through a three-entry list-`Tout` `tf.py_function` and padded per component unpacks one int32 tensor per entry (wala/ML#1436).
import tensorflow as tf


def consume(a):
    assert a.dtype == tf.int32 and a.shape.rank == 2


def encode(s):
    n = len(s.numpy())
    return [n] * n, [n], [n, n]


words = tf.data.Dataset.from_tensor_slices(["ab", "c"])
words = words.map(lambda s: tf.py_function(encode, [s], [tf.int32, tf.int32, tf.int32]))
for a, b, c in words.padded_batch(2, padded_shapes=((-1,), (-1,), (-1,))):
    consume(a)
